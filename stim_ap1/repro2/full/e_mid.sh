#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=__BENCH_ROOT__/stim_ap1/repro2/full/logs/e_mid_%j.out
source __BENCH_ROOT__/bench/env.sh
$PY __BENCH_ROOT__/stim_ap1/repro2/full/e_mid.py
