#!/bin/bash
# DNA-only ATAC arms: wait for the GPU tasks, convert, run our pipeline unchanged (hicov.py + fig_a_merged.py,
# ATAC, UNITS=_canon MINC=10), then the side-by-side table over all arms (reference on and off).
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=__BENCH_ROOT__/stim_ap1/logs/post_dna_%j.out
source __BENCH_ROOT__/bench/env.sh
B=__BENCH_ROOT__; C=$B/scooby_bench/claims/tasks_dnaonly
N=$(wc -l < $B/stim_ap1/tasks_dnaonly.txt)
until [ $(ls $C 2>/dev/null | grep -c '\.done$') -ge $N ]; do echo "[$(date +%T)] $(ls $C 2>/dev/null | grep -c '\.done$')/$N"; sleep 120; done
set -x
$PY $B/stim_ap1/convert_paper.py measured pooled_dna
$PY $B/stim_ap1/convert_paper.py embonly pooled_dna
TAGS=(_bzdna _ap1oursdna _ap1embdna _ap1measdna)
DIRS=($B/stim_ap1/out/borzoi_dna $B/stim_ap1/out/ours_pooled_dna $B/stim_ap1/pred/embonly_pooled_dna $B/stim_ap1/pred/measured_pooled_dna)
cd $B/stim_de
for i in 0 1 2 3; do
  MOD=ATAC UNITS=_canon MINC=10 MTAG=${TAGS[$i]} PRED_DIR=${DIRS[$i]} $PY hicov.py > $B/stim_ap1/logs/hicov${TAGS[$i]}.log 2>&1
  MOD=ATAC UNITS=_canon MINC=10 MTAG=${TAGS[$i]} PRED_DIR=${DIRS[$i]} $PY -c "import fig_a_merged as f; f.main('ATAC', False, hicov=True, minc=10)" > $B/stim_ap1/logs/figa${TAGS[$i]}.log 2>&1
done
UNITS=_canon MINC=10 $PY $B/stim_ap1/compare.py
echo POST DONE
