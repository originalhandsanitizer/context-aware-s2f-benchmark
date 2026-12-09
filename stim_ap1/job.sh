#!/bin/bash
# One SLURM job, NG GPUs: one worker loop per GPU over the paper-mode list, then the our-mode list (claims are shared
# across jobs through scooby_bench/worker.sh's atomic mkdir).
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00
NG=$1; LOG=$2; D=__BENCH_ROOT__/stim_ap1
for g in $(seq 0 $((NG-1))); do
  ( for tf in $D/tasks_paper.txt $D/tasks_ours.txt; do
      [ -e $tf ] && CUDA_VISIBLE_DEVICES=$g bash __BENCH_ROOT__/scooby_bench/worker.sh $tf
    done ) > ${LOG}_gpu$g.log 2>&1 &
done
wait
