#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --exclude=bamgpu101
#SBATCH --time=06:00:00
#SBATCH --output=__BENCH_ROOT__/fold4/logs/%x_%j.out
# Fold-4 inference worker: one loop per GPU claims lines of tasks.txt (atomic mkdir) and runs them.
# A task line: <output npz>|<command>; the command's log goes next to the output. Finished outputs are skipped.
F=__BENCH_ROOT__/fold4; TF=$F/tasks.txt; C=$F/claims
NG=$(nvidia-smi -L | wc -l); echo "$(hostname) gpus=$NG job=$SLURM_JOB_ID"
loop() {
  g=$1; n=$(wc -l < $TF)
  for i in $(seq 1 $n); do
    IFS='|' read -r out cmd <<< "$(sed -n "${i}p" $TF)"
    [ -e "$out" ] && continue
    mkdir $C/$i.claim 2>/dev/null || continue
    echo "[$(date +%T)] gpu$g task $i $out"
    if CUDA_VISIBLE_DEVICES=$g bash -c "$cmd" > ${out%.npz}.log 2>&1 && [ -e "$out" ]; then echo "[$(date +%T)] gpu$g task $i done"; else echo "[$(date +%T)] gpu$g task $i FAILED"; touch $C/$i.failed; fi
  done
}
for g in $(seq 0 $((NG-1))); do loop $g & done
wait
echo "[$(date +%T)] no tasks left"
