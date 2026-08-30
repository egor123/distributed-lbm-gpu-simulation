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
        y_start = remainder * (base_ny + 1) + \
            (worker_idx - remainder) * base_ny
        ny_local_real = base_ny

    # add 1 top ghost and 1 bottom ghost
    ny_local_mem = ny_local_real + 2
    ghost_bottom_offset = 1

    # setup local obstacles
    global_obs = np.zeros((ny_global, nx), dtype=np.int32)
    for obs in config['obstacle_shapes']:
        obs.apply_to_grid(global_obs, nx, ny_global)

    local_obstacles = np.zeros((ny_local_mem, nx), dtype=np.int32)
    for j in range(ny_local_mem):
        global_y = (y_start - 1 + j + ny_global) % ny_global
        local_obstacles[j, :] = global_obs[global_y, :]

    # Send purely local obstacles (no ghosts) to Master for rendering
    send_obs = np.ascontiguousarray(
        local_obstacles[ghost_bottom_offset:ghost_bottom_offset +
                        ny_local_real, :]
    )
    comm.Gatherv(send_obs, None, root=0)

    # init local state (with baseline density)
    f_in = np.zeros((ny_local_mem, nx, 9), dtype=np.float64)
    w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
    u_init = config['u_init']
    for k in range(9):
        f_in[:, :, k] = w[k] * rho0
    f_in[:, :, 1] += u_init

    # opencl setup
    platform = cl.get_platforms()[0]
    device = platform.get_devices()[0]
    context = cl.Context([device])
    queue = cl.CommandQueue(context)

    mf = cl.mem_flags
    f_in_buf = cl.Buffer(context, mf.READ_WRITE |
                         mf.COPY_HOST_PTR, hostbuf=f_in)
    f_out_buf = cl.Buffer(context, mf.READ_WRITE, f_in.nbytes)
    obstacles_buf = cl.Buffer(context, mf.READ_ONLY |
                              mf.COPY_HOST_PTR, hostbuf=local_obstacles)

    kernel_path = os.path.join(os.path.dirname(__file__), "lbm_kernel.cl")
    with open(kernel_path, "r") as f:
        program = cl.Program(context, f.read()).build()
    lbm_kernel = program.lbm_step

    with open(worker_log_path, "w") as log_file:
        log_file.write(
            f"--- Worker {rank} Process Started ({device.name}) ---\n")

    # calc neighboring ranks for the ring
    dest_up = ((worker_idx + 1) % num_workers) + 1
    dest_down = ((worker_idx - 1) % num_workers) + 1

    # boundary buffers
    row_bytes = nx * 9 * 8
    top_send = np.empty((nx, 9), dtype=np.float64)
    bot_send = np.empty((nx, 9), dtype=np.float64)
    top_recv = np.empty((nx, 9), dtype=np.float64)
    bot_recv = np.empty((nx, 9), dtype=np.float64)

    local_macro = np.empty((ny_local_real, nx, 3), dtype=np.float64)

    # main loop
    with open(worker_log_path, "a") as log_file:
        for t in range(1, nt + 1):
            # execute kernel
            t_kernel_start = time.time()
            lbm_kernel(queue, (nx, ny_local_mem), None, f_in_buf, f_out_buf, obstacles_buf,
                       np.int32(nx), np.int32(ny_local_mem), np.float64(omega))
            # transfer only boundary rows over pcie
            cl.enqueue_copy(queue, top_send, f_out_buf,
                            device_offset=(ny_local_mem - 2) * row_bytes,
                            is_blocking=False)
            cl.enqueue_copy(queue, bot_send, f_out_buf,
                            device_offset=1 * row_bytes,
                            is_blocking=True)
            dur_kernel = time.time() - t_kernel_start

            # halo exchange (mpi)
            t_halo_start = time.time()

            reqs = [
                comm.Isend([top_send, MPI.DOUBLE], dest=dest_up, tag=11),
                comm.Irecv([top_recv, MPI.DOUBLE], source=dest_up, tag=22),
                comm.Isend([bot_send, MPI.DOUBLE], dest=dest_down, tag=22),
                comm.Irecv([bot_recv, MPI.DOUBLE], source=dest_down, tag=11)
            ]
            MPI.Request.Waitall(reqs)

            # copy received halo rows into f_out_buf
            cl.enqueue_copy(queue, f_out_buf, bot_recv,
                            device_offset=0, is_blocking=False)
            cl.enqueue_copy(queue, f_out_buf, top_recv,
                            device_offset=(ny_local_mem - 1) * row_bytes,
                            is_blocking=True)

            # swap buffers
            f_in_buf, f_out_buf = f_out_buf, f_in_buf
            dur_halo = time.time() - t_halo_start

            # send data to master for rendering
            if t % plot_every == 0:
                # read full local domain
                cl.enqueue_copy(queue, f_in, f_in_buf).wait()
                # compute macro variables locally
                f_real = f_in[ghost_bottom_offset:ghost_bottom_offset + ny_local_real]
                ux = (f_real[:, :, 1] + f_real[:, :, 5] + f_real[:, :, 8]) - \
                     (f_real[:, :, 3] + f_real[:, :, 6] + f_real[:, :, 7])
                uy = (f_real[:, :, 2] + f_real[:, :, 5] + f_real[:, :, 6]) - \
                     (f_real[:, :, 4] + f_real[:, :, 7] + f_real[:, :, 8])

                local_macro[:, :, 0] = np.sqrt(ux**2 + uy**2)  # vel
                local_macro[:, :, 1] = ux  # ux
                local_macro[:, :, 2] = uy  # uy

                # send macro variables (no ghosts)
                t_gather_start = time.time()
                comm.Gatherv(np.ascontiguousarray(local_macro), None, root=0)

                dur_gather = time.time() - t_gather_start
                total_elapsed = time.time() - program_start_time

                log_file.write(
                    f"[T+{total_elapsed:08.3f}s] Step {t:05d} | Kernel+Copy: {dur_kernel:.4f}s | Halo Swap: {dur_halo:.4f}s | Gather: {dur_gather:.4f}s\n")
                log_file.flush()
