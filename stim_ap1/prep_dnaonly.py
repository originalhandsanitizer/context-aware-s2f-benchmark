"""DNA-only (no reference track) versions of the canonical-unit ATAC arms, to see how much of their performance comes
from the reference track (the same background ATAC for every cell state). Same states, peaks (training-fold) and
scoring as the reference-on runs; only --nosignal differs:
  borzoi_dna            Borzoi10M, stimulated + matched control pseudobulks (own embeddings)
  ours_pooled_dna       Bolero10M+AP1, own embedding + own AP-1
  embonly_pooled_dna    Bolero10M+AP1, stimulated embedding, AP-1 held at the controls' median
  measured_pooled_dna   Bolero10M+AP1, control embedding, AP-1 moved to the stimulated median
(the paper-mode arm is already DNA-only). Writes stim_ap1/tasks_dnaonly.txt."""
import os, joblib
B = "__BENCH_ROOT__"; S = f"{B}/stim_ap1/states"
DS = ["KA", "Fear", "MultipleSclerosis", "EE", "Stress"]
CHUNK = 60
CMD = ("source {B}/bench/env.sh && $PY {B}/stim_ap1/repro2/run_states2.py --model-dir $MODELS/{model} --dataset-key {d}+Control "
       "--genome mm10 --fasta __BENCH_ROOT__/external/genome/mm10.fa --ref-bw $SNAP/reference_bigwig/control_only/{d}.reference.bw "
       "--tiles {B}/bench/mm10_train_tiles_aligned.tsv --peaks {B}/bench/{d}_train_peaks.tsv --states {st} --state-ids {s0}:{s1} "
       "--bs ${{BS:-8}} --nosignal --out {out}")
tasks = []
for arm, model, st in [("borzoi_dna", "Borzoi10M", "ours_pooled"), ("ours_pooled_dna", "Bolero10M+AP1", "ours_pooled"),
                       ("embonly_pooled_dna", "Bolero10M+AP1", "embonly_pooled"), ("measured_pooled_dna", "Bolero10M+AP1", "measured_pooled")]:
    os.makedirs(f"{B}/stim_ap1/out/{arm}", exist_ok=True)
    for d in DS:
        f = f"{S}/{d}_{st}.joblib"; n = len(joblib.load(f)["names"])
        tasks += [CMD.format(B=B, model=model, d=d, st=f, s0=s0, s1=s0 + CHUNK, out=f"{B}/stim_ap1/out/{arm}/{d}_{s0}.npz") for s0 in range(0, n, CHUNK)]
open(f"{B}/stim_ap1/tasks_dnaonly.txt", "w").write("\n".join(tasks) + "\n"); print(len(tasks), "tasks")
