#!/bin/bash
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --output=__BENCH_ROOT__/stim_de/ablation_RNA/log_%j.out
source __BENCH_ROOT__/bench/env.sh
cd __BENCH_ROOT__/stim_de
export OMP_NUM_THREADS=4 UNITS=_canon MINC=10 MOD=RNA
$PY ablation_metrics.py && echo METRICS DONE
