#!/bin/bash
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --exclude=bamgpu101
#SBATCH --time=2-00:00:00
#SBATCH --output=__BENCH_ROOT__/bmmc_fold3/logs/%x_%j.out
# usage: sbatch -J <name> [-p gpuq --qos=bio_ai | -p kooq] train.sbatch <records> <rep> [extra args]
source __BENCH_ROOT__/bench/env.sh
export OMP_NUM_THREADS=8 RAY_TMPDIR=/tmp/ray_${USER}_${SLURM_JOB_ID}
mkdir -p $RAY_TMPDIR
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$PY -c "import torch,sys; ok=torch.cuda.is_available(); print('cuda available:', ok, flush=True); sys.exit(0 if ok else 3)" || { echo "no usable GPU on $(hostname), exiting"; exit 3; }
$PY __BENCH_ROOT__/bmmc_fold3/train_bmmc.py --records $1 --rep $2 "${@:3}"
