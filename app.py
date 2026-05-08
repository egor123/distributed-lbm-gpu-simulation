import sys
from mpi4py import MPI

from master_node import compute_master
from obstacles import CircleObstacle, RectangleObstacle
from worker_node import compute_worker


def run_simulation():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size < 2:
        if rank == 0:
            print("Error: At least 2 processes are required!", flush=True)
        sys.exit()

    if rank == 0:
        ny, nx = 300, 1000      # lattice dim (grid size)
        config = {
            'nx': nx,
            'ny': ny,
            'rho0': 1.0,        # baseline fluid density
            'tau': 0.8,         # relaxation time
            'u_init': 0.3,      # starting velocity
            'nt': 10_000,        # number of time steps
            'plot_every': 50,   # how often to render the frame
            'skip': 20,         # subsampling for the plot arrows
            'obstacle_shapes': [
                CircleObstacle(
                    x=nx//4,
                    y=ny//1.5, 
                    radius=ny//10
                ),
                RectangleObstacle(
                    x=nx//2 - 20, 
                    y=ny//4,
                    width=40, 
                    height=ny//2
                ),
                CircleObstacle(
                    x=nx//1.3, 
                    y=0, 
                    radius=ny//3
                ),
                RectangleObstacle(
                    x=nx//7, 
                    y=ny//10,
                    width=30, 
                    height=ny//3
                ),
            ]
        }
        compute_master(comm, size, config)
    else:
        compute_worker(comm, rank, size)


if __name__ == "__main__":
    run_simulation()
