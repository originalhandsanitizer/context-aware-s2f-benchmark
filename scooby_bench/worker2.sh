#!/bin/bash
# Like worker.sh, but keeps rescanning the task list until every task is done (picks up tasks
# released after a preemption, wherever they are in the list).
TF=$1; C=__BENCH_ROOT__/scooby_bench/claims/$(basename $TF .txt); mkdir -p $C
n=$(wc -l < $TF)
OWN="${SLURM_JOB_ID}_${CUDA_VISIBLE_DEVICES:-0}"
for f in $C/*.claim/owner; do [ -e "$f" ] && [ "$(cat $f)" = "$OWN" ] && rm -rf "$(dirname $f)"; done
while true; do
  left=0; ran=0
  for i in $(seq 0 $((n-1))); do
    [ -e $C/$i.done ] && continue
    left=1
    mkdir $C/$i.claim 2>/dev/null || continue
    echo $OWN > $C/$i.claim/owner
    cmd=$(sed -n "$((i+1))p" $TF)
    echo "[$(date +%T)] $(hostname) task $i: $cmd"
    if bash -c "$cmd"; then touch $C/$i.done; ran=1; else echo "task $i FAILED, released"; touch $C/$i.failed.$SLURM_JOB_ID; rm -rf $C/$i.claim; exit 1; fi
  done
  [ $left -eq 0 ] && break
  [ $ran -eq 0 ] && sleep 60          # everything left is claimed by others: wait, then rescan
done
echo "[$(date +%T)] all tasks done"
