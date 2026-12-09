#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --exclude=bamgpu101
#SBATCH --time=02:00:00
#SBATCH --array=0-11
#SBATCH --output=__BENCH_ROOT__/bmmc_fold3/logs/refp0_%A_%a.out
# ATAC signal-aware inference of the retrained Bolero with the reference signal of the retraining data
# (all 861 metacells of the retraining pseudobulks, built by scooby_ref/refcheck/build_p0_track.py).
# This is the reference signal the RNA predictions use. Tasks 0-3 are fold 3, 4-11 are fold 4.
B=__BENCH_ROOT__; source $B/bench/env.sh
R=$B/bmmc_fold3; REF=$B/scooby_ref/refcheck/p0_bmmc_whitelist861.bw
i=$SLURM_ARRAY_TASK_ID
if [ $i -lt 4 ]; then k=$i; ns=4; out=$R/preds/signal-clean-rep0-e20-refp0_${k}.npz
else k=$((i-4)); ns=8; export BENCH_SETS=$B/fold4/sets BENCH_FOLD=4; out=$B/fold4/preds/atac-signal-refp0_${k}.npz; fi
[ -e $out ] && exit 0
$PY $R/infer_fold3.py --run-dir $R/ckpt_snap/signal-clean-rep0-e20 --ckpt best --records $R/records_clean.cov5000000.joblib \
  --shard $k --nshard $ns --signal ref --ref-bw $REF --bs 8 --out $out
