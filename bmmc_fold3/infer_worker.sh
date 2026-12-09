#!/bin/bash
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --exclude=bamgpu101
#SBATCH --time=2-00:00:00
#SBATCH --output=__BENCH_ROOT__/bmmc_fold3/logs/%x_%j.out
# Long-lived inference worker: one loop per GPU claims lines of tasks.txt (atomic mkdir) and runs them.
# A task line: <snap_dir>|<records>|<out_npz>|<signal>|<shard>|<nshard>
source __BENCH_ROOT__/bench/env.sh
R=__BENCH_ROOT__/bmmc_fold3; TF=$R/tasks.txt; C=$R/claims; mkdir -p $C
NG=$($PY -c "import torch; print(torch.cuda.device_count())"); echo "$(hostname) GPUs: $NG"
OWN="${SLURM_JOB_ID}"
for f in $C/*.claim/owner; do [ -e "$f" ] && [ "$(cat $f)" = "$OWN" ] && rm -rf "$(dirname $f)"; done
loop() {
  g=$1
  while true; do
    did=0; n=$(wc -l < $TF 2>/dev/null || echo 0)
    for i in $(seq 1 $n); do
      [ -e $C/$i.done ] && continue
      mkdir $C/$i.claim 2>/dev/null || continue
      echo $OWN > $C/$i.claim/owner
      IFS='|' read -r snap rec out sig k ns <<< "$(sed -n "${i}p" $TF)"
      echo "[$(date +%T)] gpu$g task $i $out"
      if CUDA_VISIBLE_DEVICES=$g $PY $R/infer_fold3.py --run-dir $snap --ckpt best --records $rec --shard $k --nshard $ns \
           --signal $sig --bs 8 --out $out > ${out%.npz}.log 2>&1; then touch $C/$i.done; else echo "task $i FAILED"; rm -rf $C/$i.claim; fi
      did=1
    done
    [ $did -eq 0 ] && sleep 60
  done
}
for g in $(seq 0 $((NG-1))); do loop $g & done
wait
