#!/bin/bash
# RNA (gene head) panel-b (LFC) caches and unit ceilings, white theme: hicov.py, all high-coverage genes only.
# usage: sbatch light_b_rna.sh TAG   (TAG = bz | bzdna | ap1meas | ap1measdna)
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=__BENCH_ROOT__/stim_ap1/rna/logs/lbr_%x_%j.out
source __BENCH_ROOT__/bench/env.sh
B=__BENCH_ROOT__; R=$B/stim_ap1/rna; cd $B/stim_de
export THEME=light MOD=RNA UNITS=_canon MINC=10 OMP_NUM_THREADS=4 PANEL_B_DE=0 MTAG=_light_$1
case $1 in
  bz) unset PRED_DIR ;;
  bzdna) export PRED_DIR=$R/out/borzoi_dna ;;
  ap1meas) export PRED_DIR=$R/pred/measured_pooled ;;
  ap1measdna) export PRED_DIR=$R/pred/measured_pooled_dna ;;
esac
$PY hicov.py && echo LBR DONE
