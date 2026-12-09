#!/bin/bash
# convert the RNA measured-dial runs (with / without reference track) and build their panel-a caches
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=__BENCH_ROOT__/stim_ap1/rna/logs/post_meas_%j.out
source __BENCH_ROOT__/bench/env.sh
B=__BENCH_ROOT__; R=$B/stim_ap1/rna
export AP1_OUT=$R/out AP1_PRED=$R/pred
$PY $B/stim_ap1/convert_paper.py measured && $PY $B/stim_ap1/convert_paper.py measured pooled_dna && echo CONVERTED
sbatch -J lfr_ap1meas $R/light_figs_rna.sh ap1meas; sbatch -J lfr_ap1measdna $R/light_figs_rna.sh ap1measdna
