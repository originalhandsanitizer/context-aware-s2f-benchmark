#!/bin/bash
# Post-processing chain, unattended: wait for every GPU task (claims), convert paper / measured-dial predictions to
# the score format, run our pipeline (hicov.py + fig_a_merged.py, UNITS=_canon MINC=10) per model, then the
# side-by-side table (compare.py) and the check on the authors' DAR tables (repro_paper.py).
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=__BENCH_ROOT__/stim_ap1/logs/post_%j.out
source __BENCH_ROOT__/bench/env.sh
B=__BENCH_ROOT__; C=$B/scooby_bench/claims
ndone() { ls $C/$1 2>/dev/null | grep -c '\.done$'; }
NP=$(wc -l < $B/stim_ap1/tasks_paper.txt); NO=$(wc -l < $B/stim_ap1/tasks_ours.txt)
until [ $(ndone tasks_paper) -ge $NP ] && [ $(ndone tasks_ours) -ge $NO ]; do
  echo "[$(date +%T)] paper $(ndone tasks_paper)/$NP ours $(ndone tasks_ours)/$NO"; sleep 120
done
set -x
$PY $B/stim_ap1/convert_paper.py paper
$PY $B/stim_ap1/convert_paper.py measured
$PY $B/stim_ap1/repro_paper.py
TAGS=(_ap1paper _ap1ours _ap1meas); DIRS=($B/stim_ap1/pred/paper $B/stim_ap1/out/ours_pooled $B/stim_ap1/pred/measured_pooled)
cd $B/stim_de
for i in 0 1 2; do
  MOD=ATAC UNITS=_canon MINC=10 MTAG=${TAGS[$i]} PRED_DIR=${DIRS[$i]} $PY hicov.py > $B/stim_ap1/logs/hicov${TAGS[$i]}.log 2>&1
  MOD=ATAC UNITS=_canon MINC=10 MTAG=${TAGS[$i]} PRED_DIR=${DIRS[$i]} $PY -c "import fig_a_merged as f; f.main('ATAC', False, hicov=True, minc=10)" > $B/stim_ap1/logs/figa${TAGS[$i]}.log 2>&1
done
UNITS=_canon MINC=10 $PY $B/stim_ap1/compare.py
echo POST DONE
