#!/bin/bash
# Finish the RNA LFC grid unattended: wait for the control own-AP-1 runs (tasks_rna_ctrl.txt, releasing claims of
# GPU jobs that ended), convert the measured dial with them, build the panel-b caches, render fig_b_grid.py (RNA).
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=__BENCH_ROOT__/stim_ap1/rna/logs/rna_lfc_watch_%j.out
source __BENCH_ROOT__/bench/env.sh
B=__BENCH_ROOT__; R=$B/stim_ap1/rna; C=$B/scooby_bench/claims/tasks_rna_ctrl; N=$(wc -l < $R/tasks_rna_ctrl.txt)
while [ $(ls $C 2>/dev/null | grep -c '\.done$') -lt $N ]; do
  alive=$(squeue -u $USER -h -o "%i" | tr '\n' ' ')
  for f in $C/*.claim; do [ -e "$f/owner" ] || continue; o=$(cut -d_ -f1 < $f/owner); i=$(basename $f .claim)
    [ -e $C/$i.done ] && continue; case " $alive " in *" $o "*) ;; *) rm -rf "$f"; echo "[$(date +%T)] released $i (job $o ended)";; esac; done
  echo "[$(date +%T)] $(ls $C | grep -c '\.done$')/$N"; sleep 120
done
export AP1_OUT=$R/out AP1_PRED=$R/pred
$PY $B/stim_ap1/convert_paper.py measured && $PY $B/stim_ap1/convert_paper.py measured pooled_dna && echo CONVERTED
j1=$(sbatch --parsable -J lbr_ap1meas $R/light_b_rna.sh ap1meas); j2=$(sbatch --parsable -J lbr_ap1measdna $R/light_b_rna.sh ap1measdna)
while squeue -h -j $j1,$j2 2>/dev/null | grep -q .; do sleep 30; done
cd $B/stim_de && MOD=RNA THEME=light $PY fig_b_grid.py && echo RNA LFC GRID DONE
