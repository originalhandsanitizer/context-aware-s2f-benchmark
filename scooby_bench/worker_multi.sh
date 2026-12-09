#!/bin/bash
# One SLURM job, NG GPUs: one worker loop per GPU (worker.sh claims tasks atomically).
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00
TF=$1; NG=$2
for g in $(seq 0 $((NG-1))); do
  CUDA_VISIBLE_DEVICES=$g bash __BENCH_ROOT__/scooby_bench/worker.sh $TF > ${3}_gpu$g.log 2>&1 &
done
wait
