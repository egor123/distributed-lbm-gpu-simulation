import os
import time
import numpy as np
import pyopencl as cl
from mpi4py import MPI

def compute_worker(comm, rank, size):
    program_start_time = time.time()

    # config
    config = comm.bcast(None, root=0)
    nx, ny_global = config['nx'], config['ny']
    nt, tau = config['nt'], config['tau']
    omega, rho0 = 1 / tau, config['rho0']
    plot_every = config['plot_every']

    # setup output dir
    output_dir = "./output"
    os.makedirs(output_dir, exist_ok=True)
    worker_log_path = os.path.join(output_dir, f"worker_{rank}_logs.txt")

    # domain
    num_workers = size - 1
    worker_idx = rank - 1
    base_ny = ny_global // num_workers
    remainder = ny_global % num_workers
    
    # domain boundaries (global coordinates)
    if worker_idx < remainder:
        y_start = worker_idx * (base_ny + 1)
        ny_local_real = base_ny + 1
    else:
        y_start = remainder * (base_ny + 1) + (worker_idx - remainder) * base_ny
        ny_local_real = base_ny

    # add 1 top ghost and 1 bottom ghost
    ny_local_mem = ny_local_real + 2
    ghost_bottom_offset = 1    

    # local domain boundaries (global coordinates)
    y_start = worker_idx * base_ny
    y_end = y_start + base_ny + (remainder if worker_idx == num_workers - 1 else 0)
    ny_local_real = y_end - y_start

    # setup local obstacles
    global_obs = np.zeros((ny_global, nx), dtype=np.int32)
    for obs in config['obstacle_shapes']:
        obs.apply_to_grid(global_obs, nx, ny_global)
    
    local_obstacles = np.zeros((ny_local_mem, nx), dtype=np.int32)
    for j in range(ny_local_mem):
        global_y = (y_start - 1 + j + ny_global) % ny_global
        local_obstacles[j, :] = global_obs[global_y, :]

    # Send purely local obstacles (no ghosts) to Master for rendering
    comm.Gatherv(np.ascontiguousarray(local_obstacles[ghost_bottom_offset:ghost_bottom_offset+ny_local_real, :]), None, root=0)

    # init local state (with baseline density)
    f_in = np.zeros((ny_local_mem, nx, 9), dtype=np.float64)
    w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
    u_init = config['u_init']
    for k in range(9):
        f_in[:, :, k] = w[k] * rho0
    f_in[:, :, 1] += u_init

    # opencl setup
    kernel_path = os.path.join(os.path.dirname(__file__), "lbm_kernel.cl")
    with open(kernel_path, "r") as f:
        kernel_code = f.read()

    platform = cl.get_platforms()[0]
    device = platform.get_devices()[0]
    context = cl.Context([device])
    queue = cl.CommandQueue(context)


    with open(worker_log_path, "w") as log_file:
        log_file.write(f"--- Worker {rank} Process Started ({device.name}) ---\n")

    # allocate memory buffs on the gpu
    mf = cl.mem_flags
    f_in_buf = cl.Buffer(context, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=f_in)
    f_out_buf = cl.Buffer(context, mf.READ_WRITE, f_in.nbytes)
    obstacles_buf = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=local_obstacles)

    # compile kernel
    program = cl.Program(context, kernel_code).build()
    lbm_kernel = program.lbm_step

    # calc neighboring ranks for the ring
    dest_up = ((worker_idx + 1) % num_workers) + 1
    dest_down = ((worker_idx - 1) % num_workers) + 1

    # main loop
    with open(worker_log_path, "a") as log_file:
        for t in range(1, nt + 1):
            # execute kernel
            t_kernel_start = time.time()
            lbm_kernel(queue, (nx, ny_local_mem), None, f_in_buf, f_out_buf, obstacles_buf,
                       np.int32(nx), np.int32(ny_local_mem), np.float64(omega))
            # get data back (needed for ghost layers)
            cl.enqueue_copy(queue, f_in, f_out_buf).wait()
            dur_kernel = time.time() - t_kernel_start

            # halo exchange (mpi)
            t_halo_start = time.time()
            reqs = []
            # send top edge (-2) & receive from top neighbor into top ghost (-1)
            top_send = np.ascontiguousarray(f_in[-2, :, :])
            top_recv = np.empty((nx, 9), dtype=np.float64)
            reqs.append(comm.Isend([top_send, MPI.DOUBLE], dest=dest_up, tag=11))
            reqs.append(comm.Irecv([top_recv, MPI.DOUBLE], source=dest_up, tag=22))
            # send bottom edge (1) & receive from bottom neighbor into bottom ghost (0)
            bot_send = np.ascontiguousarray(f_in[1, :, :])
            bot_recv = np.empty((nx, 9), dtype=np.float64)
            reqs.append(comm.Isend([bot_send, MPI.DOUBLE], dest=dest_down, tag=22))
            reqs.append(comm.Irecv([bot_recv, MPI.DOUBLE], source=dest_down, tag=11))

            MPI.Request.Waitall(reqs)
            f_in[-1, :, :] = top_recv
            f_in[0, :, :] = bot_recv

            # push updated back and swap
            cl.enqueue_copy(queue, f_out_buf, f_in).wait()
            f_in_buf, f_out_buf = f_out_buf, f_in_buf
            dur_halo = time.time() - t_halo_start

            # send data to master for rendering
            if t % plot_every == 0:
                # send only real local domain (no ghosts)
                t_gather_start = time.time()
                real_domain = np.ascontiguousarray(f_in[ghost_bottom_offset:ghost_bottom_offset+ny_local_real, :, :])
                comm.Gatherv(real_domain, None, root=0)

                dur_gather = time.time() - t_gather_start
                total_elapsed = time.time() - program_start_time

                log_file.write(f"[T+{total_elapsed:08.3f}s] Step {t:05d} | Kernel+Copy: {dur_kernel:.4f}s | Halo Swap: {dur_halo:.4f}s | Gather: {dur_gather:.4f}s\n")
                log_file.flush()