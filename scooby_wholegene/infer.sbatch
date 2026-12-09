#!/bin/bash
#SBATCH --job-name=scwg_infer
#SBATCH --output=__BENCH_ROOT__/scooby_wholegene/logs/%x_%A_%a.out
#SBATCH --partition=gpuq
#SBATCH --qos=bio_ai
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --exclude=bamgpu101
# usage: sbatch --array=0-(N-1) --export=ALL,NS=N infer.sbatch ; smoke: sbatch --export=ALL,SMOKE=1 infer.sbatch
source __BENCH_ROOT__/scooby_bench/env_scooby.sh
cd __BENCH_ROOT__/scooby_wholegene
nvidia-smi --query-gpu=name --format=csv,noheader
if [ -n "$SMOKE" ]; then $SPY run_scooby_wholegene.py --nshard 400 --limit 3 --out preds/smoke.npz; exit; fi
OUT=preds/genes_$SLURM_ARRAY_TASK_ID.npz
[ -f $OUT ] && { echo "exists $OUT"; exit 0; }
$SPY run_scooby_wholegene.py --shard $SLURM_ARRAY_TASK_ID --nshard $NS --out $OUT
