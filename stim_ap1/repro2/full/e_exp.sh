#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=__BENCH_ROOT__/stim_ap1/repro2/full/logs/e_exp_%j.out
source __BENCH_ROOT__/bench/env.sh
$PY __BENCH_ROOT__/stim_ap1/repro2/full/e_exp_compute.py
