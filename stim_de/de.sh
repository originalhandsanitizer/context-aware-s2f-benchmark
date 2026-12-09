#!/bin/bash
#SBATCH --job-name=deseq
#SBATCH --partition=cpuq
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-9
#SBATCH --output=__BENCH_ROOT__/stim_de/logs/de_%a.out
export LD_LIBRARY_PATH="/grid/it/easybuild/easybuild5/software/GCCcore/13.3.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" OMP_NUM_THREADS=1
M=(RNA RNA RNA RNA RNA ATAC ATAC ATAC ATAC ATAC); D=(KA EE Fear Stress MultipleSclerosis KA EE Fear Stress MultipleSclerosis)
i=$SLURM_ARRAY_TASK_ID
__BENCH_ROOT__/de_venv/bin/python __BENCH_ROOT__/stim_de/de.py ${M[$i]} ${D[$i]}
