#!/bin/bash
# RNA: after the shuffled no-ref tasks: convert unit-level null arms (DNA-only, plus whatever ref is ready), metrics, figure
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=4
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=__BENCH_ROOT__/stim_de/ablation_RNA/post_%j.out
source __BENCH_ROOT__/bench/env.sh
B=__BENCH_ROOT__; C=$B/scooby_bench/claims/${CLAIMS:-tasks_rna_null}
for i in ${WAIT_IDX:-154 155}; do until [ -e $C/$i.done ]; do sleep 20; done; done; echo "[$(date +%T)] tasks done"
export OMP_NUM_THREADS=4 UNITS=_canon MINC=10 MOD=RNA AP1_OUT=$B/stim_ap1/rna/out AP1_PRED=$B/stim_ap1/rna/pred
$PY $B/stim_ap1/convert_paper.py unit pooled_dna && $PY $B/stim_ap1/convert_paper.py unit pooled && echo "[$(date +%T)] CONVERTED"
cd $B/stim_de && $PY ablation_metrics.py && echo "[$(date +%T)] METRICS DONE" && $PY ablation_figure.py > ablation_RNA/figure.log 2>&1 && echo "[$(date +%T)] FIGURE DONE"
