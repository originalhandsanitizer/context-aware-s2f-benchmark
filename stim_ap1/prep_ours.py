"""Our-mode states: every canonical stimulated pseudobulk with its own cell input and its own reconstructed AP-1 score,
and every matched control pseudobulk (ctrl_pred) with its own cell input and score. Reference signal on (as in the
Borzoi10M runs this is compared with). Score column from stim_ap1/ap1_scores.tsv (ap1_scale.py).
usage: prep_ours.py TAG SCORECOL   -> stim_ap1/out/ours_<TAG>/ and stim_ap1/tasks_ours.txt (appended)
"""
import sys, joblib, numpy as np, pandas as pd
B = "__BENCH_ROOT__"
DS = ["KA", "Fear", "MultipleSclerosis", "EE", "Stress"]
CHUNK = 60
CMD = ("source {B}/bench/env.sh && $PY {B}/stim_ap1/run_ap1_states.py --model-dir $MODELS/Bolero10M+AP1 --dataset-key {d}+Control "
       "--genome mm10 --fasta __BENCH_ROOT__/external/genome/mm10.fa --ref-bw $SNAP/reference_bigwig/control_only/{d}.reference.bw "
       "--tiles {B}/bench/mm10_train_tiles_aligned.tsv --peaks {B}/bench/{d}_train_peaks.tsv --states {st} --state-ids {s0}:{s1} "
       "--bs ${{BS:-8}} --out {out}")


def main(tag, col):
    sc = pd.read_csv(f"{B}/stim_ap1/ap1_scores.tsv", sep="\t").set_index(["dataset", "pseudobulk"])[col]
    tasks = []
    for d in DS:
        S = joblib.load(f"{B}/stim_rna/sets/{d}_states.joblib"); idx = {n: i for i, n in enumerate(S["names"])}
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units_canon.tsv", sep="\t", keep_default_na=False)
        names = list(U.pseudobulk) + sorted({q for s in U.ctrl_pred for q in s.split("|")})
        st = f"{B}/stim_ap1/states/{d}_ours_{tag}.joblib"
        joblib.dump(dict(names=names, cell=S["cell"][[idx[n] for n in names]], ap1=sc.loc[d].loc[names].values.astype(np.float32)), st)
        for s0 in range(0, len(names), CHUNK):
            tasks.append(CMD.format(B=B, d=d, st=st, s0=s0, s1=s0 + CHUNK, out=f"{B}/stim_ap1/out/ours_{tag}/{d}_{s0}.npz"))
        print(d, len(names), "states; AP-1 stim median", np.median(sc.loc[d].loc[list(U.pseudobulk)]).round(2),
              "ctrl median", np.median(sc.loc[d].loc[names[len(U):]]).round(2))
    import os; os.makedirs(f"{B}/stim_ap1/out/ours_{tag}", exist_ok=True)
    with open(f"{B}/stim_ap1/tasks_ours.txt", "a") as f:
        f.write("\n".join(tasks) + "\n")
    print(len(tasks), "tasks appended")



def measured_dial(tag, col):
    """Measured-dial arm: each matched control pseudobulk keeps its own cell input; only the AP-1 input is moved from
    its own score to the median score of its unit's stimulated pseudobulks (a realistic AP-1 shift, cf. the paper's
    fixed -1.5 -> +8). States are named '<ctrl>@<cls>|<group>'."""
    sc = pd.read_csv(f"{B}/stim_ap1/ap1_scores.tsv", sep="\t").set_index(["dataset", "pseudobulk"])[col]
    tasks = []
    for d in DS:
        S = joblib.load(f"{B}/stim_rna/sets/{d}_states.joblib"); idx = {n: i for i, n in enumerate(S["names"])}
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units_canon.tsv", sep="\t", keep_default_na=False)
        names, cells, vals = [], [], []
        for (k, g), u in U.groupby(["cls", "group"]):
            v = float(np.median(sc.loc[d].loc[list(u.pseudobulk)]))
            for c in u.ctrl_pred.iloc[0].split("|"):
                names.append(f"{c}@{k}|{g}"); cells.append(S["cell"][idx[c]]); vals.append(v)
        st = f"{B}/stim_ap1/states/{d}_measured_{tag}.joblib"
        joblib.dump(dict(names=names, cell=np.stack(cells), ap1=np.array(vals, np.float32)), st)
        for s0 in range(0, len(names), CHUNK):
            tasks.append(CMD.format(B=B, d=d, st=st, s0=s0, s1=s0 + CHUNK, out=f"{B}/stim_ap1/out/measured_{tag}/{d}_{s0}.npz"))
        print(d, len(names), "measured-dial states")
    import os; os.makedirs(f"{B}/stim_ap1/out/measured_{tag}", exist_ok=True)
    with open(f"{B}/stim_ap1/tasks_ours.txt", "a") as f:
        f.write("\n".join(tasks) + "\n")
    print(len(tasks), "tasks appended")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2]); measured_dial(sys.argv[1], sys.argv[2])
