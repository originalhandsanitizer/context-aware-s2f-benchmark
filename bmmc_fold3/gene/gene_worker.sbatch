#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --exclude=bamgpu101
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=__BENCH_ROOT__/bmmc_fold3/gene/logs/%x_%j.out
# one worker process per allocated GPU
NG=$(nvidia-smi -L | wc -l); echo "$(hostname) gpus=$NG"
for g in $(seq 0 $((NG-1))); do __BENCH_ROOT__/bmmc_fold3/gene/gene_worker.sh $g & done
wait
