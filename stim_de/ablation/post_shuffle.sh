#!/bin/bash
# after tasks_shuffle: convert, hicov.py (change metric) for the four shuffled-AP-1 arms, rerun ablation metrics and figures
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --output=__BENCH_ROOT__/stim_de/ablation/post_shuffle_%j.out
source __BENCH_ROOT__/bench/env.sh
B=__BENCH_ROOT__; C=$B/scooby_bench/claims/tasks_shuffle
until [ $(ls $C 2>/dev/null | grep -c '\.done$') -ge 196 ]; do sleep 30; done
export OMP_NUM_THREADS=2 UNITS=_canon MINC=10 MOD=ATAC
$PY $B/stim_ap1/convert_paper.py shuffle pooled && $PY $B/stim_ap1/convert_paper.py shuffle pooled_dna && echo CONVERTED
cd $B/stim_de
for a in shufctrl shufstim; do for t in "" _dna; do
  MTAG=_ap1${a}${t/_/} PRED_DIR=$B/stim_ap1/pred/${a}_pooled$t PANEL_B_DE=0 $PY hicov.py > ablation/hicov_${a}$t.log 2>&1 &
done; done
wait; echo HICOV DONE
$PY ablation_metrics.py && echo METRICS DONE
