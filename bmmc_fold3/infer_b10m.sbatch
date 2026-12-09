#!/bin/bash
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --exclude=bamgpu101
#SBATCH --time=04:00:00
#SBATCH --output=__BENCH_ROOT__/bmmc_fold3/logs/%x_%j.out
# Published Bolero-10M on all BMMC test peaks (S and B), 111 pure + metacell-disjoint states; usage: <signal bin|none> <shard> <nshard>
source __BENCH_ROOT__/bench/env.sh
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "no usable GPU on $(hostname)"; exit 3; }
$PY __BENCH_ROOT__/scooby_bench/run_bolero_collapsed.py --mode atac --model-dir $MODELS/Borzoi10M \
  --ref-bw $SNAP/reference_bigwig/NeurIPSBMMC/reference.bw --fasta __BENCH_ROOT__/ref_ucsc/hg38.fa \
  --states __BENCH_ROOT__/bmmc_fold3/b10m_states_disjoint.joblib --signal $1 --shard $2 --nshard $3 --bs 8 \
  --out __BENCH_ROOT__/bmmc_fold3/preds/b10m_${1}_$2.npz
