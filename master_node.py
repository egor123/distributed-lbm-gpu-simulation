import os
import sys
import time
import shutil
import threading
import queue
import numpy as np
from make_gif import create_gif
from plot_metrics import plot_performance_logs
import render_worker
from mpi4py import MPI


def compute_master(comm, size, config):
    program_start_time = time.time()
    # config
    nx, ny = config['nx'], config['ny']
    nt = config['nt']
    plot_every = config['plot_every']

    # setup output dir
    output_dir = "./output"
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    master_log_path = os.path.join(output_dir, "master_logs.txt")

    with open(master_log_path, "w") as log_file:
        log_file.write("--- Master Process Started ---\n")

    # broadcast config
    comm.bcast(config, root=0)
    print(f"[Master] Config broadcasted to {size - 1} workers", flush=True)

    # domain
    num_workers = size - 1
    base_rows = ny // num_workers
    remainder = ny % num_workers

    channels = 3  # (vel, ux, uy)
    counts = [0] * size
    displacements = [0] * size

    for i in range(1, size):
        worker_idx = i - 1
        rows = base_rows + (1 if worker_idx < remainder else 0)
        counts[i] = rows * nx * channels

    for i in range(1, size):
        displacements[i] = displacements[i-1] + counts[i-1]

    # receive obstacles
    global_obstacles = np.empty((ny, nx), dtype=np.int32)
    obs_counts = [c // channels for c in counts]
    obs_disps = [d // channels for d in displacements]

    dummy_send_int = np.empty(0, dtype=np.int32)
    comm.Gatherv(dummy_send_int, [global_obstacles,
                 obs_counts, obs_disps, MPI.INT], root=0)
    masked_obstacles = np.ma.masked_where(
        global_obstacles == 0, global_obstacles)

    # setup rendering queue
    render_queue = queue.Queue()
    render_thread = threading.Thread(
        target=render_worker.render_worker,
        args=(render_queue, config, masked_obstacles, output_dir,
              program_start_time),
        daemon=True
    )
    render_thread.start()

    macro_full = np.empty((ny, nx, channels), dtype=np.float64)
    dummy_send_float = np.empty(0, dtype=np.float64)

    # main loop
    with open(master_log_path, "a") as log_file:
        for t in range(1, nt + 1):
            if t % plot_every == 0:
                # gather full data from workers
                t_gather_start = time.time()
                comm.Gatherv(dummy_send_float, [
                             macro_full, counts, displacements, MPI.DOUBLE], root=0)
                dur_gather = time.time() - t_gather_start

                vel = macro_full[:, :, 0]
                ux  = macro_full[:, :, 1]
                uy  = macro_full[:, :, 2]

                # explosion detector (may happen due to overflow (bad config))
                if np.isnan(vel[0, 0]) or np.isinf(vel[0, 0]):
                    print(
                        f"\n[!] OVERFLOW: Simulation exploded at step {t}!", flush=True)
                    render_queue.put(None)
                    render_thread.join()
                    comm.Abort(1)

                render_queue.put((t, vel.copy(), ux.copy(), uy.copy()))

                total_elapsed = time.time() - program_start_time

                log_file.write(
                    f"[T+{total_elapsed:08.3f}s] Step {t:05d} | MPI Gather: {dur_gather:.4f}s\n")
                log_file.flush()

    print(
        "\n[Master] Computation complete. Waiting for background rendering to finish...", flush=True)
    render_queue.put(None)
    render_thread.join()

    final_elapsed = time.time() - program_start_time
    print(
        f"[Master] All frames rendered and saved. Simulation Complete in {final_elapsed:.2f} seconds.", flush=True)
    plot_performance_logs()
    create_gif()
