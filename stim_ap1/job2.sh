#!/bin/bash
# One SLURM job, NG GPUs: one worker loop per GPU over the given task lists in order (claims shared through
# scooby_bench/worker.sh's atomic mkdir). usage: job2.sh NG LOGPREFIX TASKFILE...
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
NG=$1; LOG=$2; shift 2
for g in $(seq 0 $((NG-1))); do
  ( for tf in "$@"; do CUDA_VISIBLE_DEVICES=$g bash __BENCH_ROOT__/scooby_bench/worker.sh $tf; done ) > ${LOG}_gpu$g.log 2>&1 &
done
wait
