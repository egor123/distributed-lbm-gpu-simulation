# Distributed GPU-Accelerated Lattice Boltzmann Fluid Simulation

A distributed computational fluid dynamics (CFD) simulation using the Lattice Boltzmann Method (LBM). This project uses  **PyOpenCL** for local GPU hardware acceleration and **mpi4py** (MPI) for distributed computing across multiple nodes/processes, utilizing a Domain Decomposition model with a Ring Topology for boundary halo exchanges.

## Simulation Result
![Simulation Render](docs/simulation_render.gif)
*(Above: Velocity magnitude and directional vectors flowing around custom obstacle shapes).*

## Requirements, Installation & Running

1. Install an MPI backend on your machine (e.g., MSMPI for Windows, OpenMPI for Linux/macOS).

2. Install the required Python packages:

```
pip install -r ./requirements.txt
```
*Note: You must have compatible OpenCL drivers installed for your GPU, whith support of double precision computations.*

3. Run the core application via mpirun. You must specify at least 2 processes (1 Master + N Workers).

```
mpirun -n 4 python app.py
```

## Running on SLURM HPC

To execute this project on a Slurm-based High Performance Computing (HPC) cluster, you need to prepare an isolated Python environment `cdf_env` and submit the job using the provided batch script.

```
./run_and_monitor.sh cdfjob.sbatch
```

## Simulation Configuration

The core physics and visual properties of the simulation are defined in the `config` dictionary inside `app.py`. The Master node defines these parameters and broadcasts them to all computational workers.

```python
# app.py

ny, nx = 300, 1000      # lattice dim (grid size)
config = {
    'nx': nx,
    'ny': ny,
    'rho0': 1.0,        # baseline fluid density
    'tau': 0.8,         # relaxation time
    'u_init': 0.3,      # starting velocity
    'nt': 10_000,       # number of time steps
    'plot_every': 50,   # how often to render the frame
    'skip': 20,         # subsampling for the plot arrows
    'obstacle_shapes': [
        CircleObstacle(
            x=50,
            y=70, 
            radius=100
        ),
        RectangleObstacle(
            x=130, 
            y=250,
            width=40, 
            height=500
        )
    ]
}
```

## Output

After the simulation finishes populating the `output/` directory, with results of simulation and log files.

## System Architecture

This project is built on a Master-Worker paradigm where the Master node handles synchronization, logging, and offloads rendering to a concurrent background thread, while Worker nodes handle the heavy OpenCL D2Q9 physics equations.

![Architecture](docs/architecture.svg)

## Domain Partitioning & Halo Exchange

To distribute the workload without breaking fluid continuity, the global grid is horizontally sliced. Ghost layers are exchanged using a Ring Topology.

![Partitioning](docs/partitioning.svg)

## Execution Sequence

![Execution](docs/execution.svg)

## GPU Physics Kernel (D2Q9 LBM)

![Kernel](docs/kernel.svg)

## Performance Profiling

Because LBM simulations require heavy synchronization, network overhead is a primary bottleneck.

![Perfomance](docs/performance_chart.png)
*Lattice dimensions: 300 x 1000<br>Hardware setup: 11th Gen Intel Core i7-11800H @ 2.30Ghz, NVIDIA RTX 3070 Laptop GPU 8GB, 32GB RAM*