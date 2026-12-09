#!/bin/bash
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=__BENCH_ROOT__/stim_de/obs_ceiling/log_%x_%j.out
source __BENCH_ROOT__/bench/env.sh
cd __BENCH_ROOT__/stim_de
MOD=${MOD:-ATAC} UNITS=_canon $PY obs_ceiling.py $1 && echo CEIL DONE
