#!/bin/bash
# Claims tasks (one command per line of TASKFILE) with atomic mkdir, so any number of jobs on any QOS can share a list.
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
TF=$1; C=__BENCH_ROOT__/scooby_bench/claims/$(basename $TF .txt); mkdir -p $C
n=$(wc -l < $TF)
OWN="${SLURM_JOB_ID}_${CUDA_VISIBLE_DEVICES:-0}"
# a requeued (preempted) job releases what it had claimed before
for f in $C/*.claim/owner; do [ -e "$f" ] && [ "$(cat $f)" = "$OWN" ] && rm -rf "$(dirname $f)"; done
for i in $(seq 0 $((n-1))); do
  [ -e $C/$i.done ] && continue
  mkdir $C/$i.claim 2>/dev/null || continue
  echo $OWN > $C/$i.claim/owner
  cmd=$(sed -n "$((i+1))p" $TF)
  echo "[$(date +%T)] $(hostname) task $i: $cmd"
  if bash -c "$cmd"; then touch $C/$i.done; else echo "task $i FAILED, released"; touch $C/$i.failed.$SLURM_JOB_ID; rm -rf $C/$i.claim; exit 1; fi
done
echo "[$(date +%T)] no tasks left"
