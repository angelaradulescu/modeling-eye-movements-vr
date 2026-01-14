#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-9
#SBATCH --time=24:00:00
#SBATCH --mem-per-cpu=4GB
#SBATCH --job-name=visualsearch
#SBATCH --mail-type=ALL
#SBATCH --mail-user=svo213@nyu.edu
#SBATCH --output=visualsearch_%j.out

i=${SLURM_ARRAY_TASK_ID}

cd /Desktop/VisualSearch/MetaMDP/

python train_model.py --quiet --direc=out_$i

echo "Done"
