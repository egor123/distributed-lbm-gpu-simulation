from matplotlib import cm
import matplotlib.pyplot as plt
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')


def render_worker(q, config, masked_obstacles, output_dir, program_start_time):
    # config
    nx, ny = config['nx'], config['ny']
    nt, skip = config['nt'], config['skip']
    grid_y, grid_x = np.mgrid[0:ny:skip, 0:nx:skip]

    obstacle_quiver_mask = masked_obstacles[::skip, ::skip] > 0

    fig, ax = plt.subplots()
    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    log_path = os.path.join(frames_dir, "render_logs.txt")

    with open(log_path, "w") as log_file:
        log_file.write("--- Rendering Thread Started ---\n")

        while True:
            data = q.get()
            if data is None:
                q.task_done()
                break

            t, vel, ux, uy = data
            step_start_time = time.time()

            ux_plot = ux[::skip, ::skip].copy()
            uy_plot = uy[::skip, ::skip].copy()

            ux_plot[obstacle_quiver_mask] = np.nan
            uy_plot[obstacle_quiver_mask] = np.nan

            # render
            ax.clear()
            ax.imshow(vel, cmap=cm.viridis, origin='lower')
            ax.quiver(grid_x, grid_y, ux_plot, uy_plot,
                      color='white', pivot='mid', scale=10, alpha=0.8)
            ax.imshow(masked_obstacles, cmap='gist_heat',
                      origin='lower', zorder=10)
            ax.set_title(f"Velocity Magnitude & Direction (Step {t}/{nt})")

            # save frame
            frame_path = os.path.join(frames_dir, f"frame_{t}.png")
            plt.savefig(frame_path, dpi=120, bbox_inches='tight')

            render_duration = time.time() - step_start_time
            total_elapsed = time.time() - program_start_time
            log_file.write(
                f"[T+{total_elapsed:08.3f}s] Step {t:05d} | Render & Save: {render_duration:.4f} sec\n")
            log_file.flush()

            # frame is done
            q.task_done()
    plt.close(fig)
