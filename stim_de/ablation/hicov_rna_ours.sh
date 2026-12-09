#!/bin/bash
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=__BENCH_ROOT__/stim_de/ablation/hicov_rna_%x_%j.out
source __BENCH_ROOT__/bench/env.sh
cd __BENCH_ROOT__/stim_de
MOD=RNA UNITS=_canon MINC=10 PANEL_B_DE=0 MTAG=$1 PRED_DIR=$2 OMP_NUM_THREADS=4 $PY hicov.py && echo HICOV DONE
