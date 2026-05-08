#!/bin/bash

#SBATCH -J cdf_job
#SBATCH -p gpu
#SBATCH --ntasks=4
# #SBATCH -w falcon[1-6] # not able to get enouth of the same type
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH -t 00:20:00

#SBATCH --output=slurm_logs/slurm-%j.out
#SBATCH --error=slurm_logs/slurm-%j.err

module purge

export LMOD_QUIET=1

module load gcc/9.2.0
module load python/3.9.12
module load py-mpi4py/3.1.3
module load py-numpy/1.22.0
module load py-pyopencl/2020.2.2
module load py-matplotlib/3.5.3
module load py-pillow/10.0.0

cd $HOME/ds/cdf/
mkdir -p ./output

hostname
echo '# nodes: ----------------'
printenv SLURM_NNODES
echo '# tasks per node: -------------'

export OMPI_MCA_mca_base_component_show_load_errors=0
export PYOPENCL_COMPILER_OUTPUT=0

echo "Python:"
which python

python -c "import pyopencl; print('pyopencl OK')"

echo "run py"
mpirun -n $SLURM_NTASKS python3 ./app.py
echo "job complete!"