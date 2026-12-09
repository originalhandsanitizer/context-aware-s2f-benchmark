#!/bin/bash
# claim-based gene inference worker: one task at a time per GPU. Task line: arm|mode|shard|nshard.
# Waits for the arm's training success flag; claims with mkdir; a requeued job releases its own claims.
# usage (inside an sbatch allocation): gene_worker.sh <gpu_index>
source __BENCH_ROOT__/bench/env.sh
D=__BENCH_ROOT__/bmmc_fold3/gene; G=$1; ME="${SLURM_JOB_ID}_g$G"; TASKS=${TASKS:-$D/tasks_e20.txt}
for c in $D/claims/*; do [ -f "$c/owner" ] && grep -q "^${SLURM_JOB_ID}_" "$c/owner" && rm -rf "$c"; done
while true; do
  left=0
  while IFS='|' read -r arm mode k n; do
    out=$D/preds/$arm-e20-${mode}_${k}of$n.npz; [ -f $out ] && continue; left=1
    flag=$D/runs/NeurIPSBMMC-gene-$arm-scoobysplit-clean-rep0-e20/model/NeurIPSBMMC-gene-$arm-scoobysplit-clean-rep0-e20.lora.success.flag
    if [ ! -f $flag ]; then   # or: epoch 20 finished and its checkpoint had >= 3 min to be written
      ei=${flag%.success.flag}.epoch_info.pt; [ -f $ei ] || continue
      [ $(( $(date +%s) - $(stat -c %Y $ei) )) -ge 180 ] || continue
      $PY -c "import torch,sys; sys.exit(0 if torch.load('$ei', weights_only=False)['epoch'] >= 20 else 1)" 2>/dev/null || continue
    fi
    c=$D/claims/$arm-$mode-$k-$n; mkdir $c 2>/dev/null || continue; echo $ME > $c/owner
    echo "$(date +%T) $ME start $arm $mode $k/$n"
    CUDA_VISIBLE_DEVICES=$G $PY $D/infer_gene_fold3.py --run-dir $D/runs/NeurIPSBMMC-gene-$arm-scoobysplit-clean-rep0-e20 --signal $mode --shard $k --nshard $n $EXTRA --out $out > $D/preds/$arm-e20-${mode}_${k}of$n.log 2>&1 \
      && echo "$(date +%T) $ME done $arm $mode $k/$n" || { echo "$(date +%T) $ME FAILED $arm $mode $k/$n"; rm -rf $c; }
    continue 2
  done < $TASKS
  [ $left = 0 ] && { echo "$(date +%T) $ME all tasks done"; exit 0; }
  sleep 30
done
