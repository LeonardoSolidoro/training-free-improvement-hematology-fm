#!/bin/bash 
#SBATCH --account=hai_1421 
#SBATCH --partition=dc-hwai 
#SBATCH --nodes=1 
#SBATCH --gres=gpu:1 
#SBATCH --cpus-per-task=16 
#SBATCH --time=02:00:00 
#SBATCH --job-name=myjob 
#SBATCH --output=/p/project1/hai_1421/%u/results/logs/%x-%j.out

source /p/project1/hai_1421/$USER/env.sh 
export HF_HUB_OFFLINE=1 
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK 

srun python train.py --data /p/project1/hai_1421/shared/bsccm/data