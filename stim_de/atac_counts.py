"""Raw fragment counts per pseudobulk on the training-fold scored peaks (the counts behind stim_atac's CPM truth):
held-out stimulated pseudobulks and all their matched control pseudobulks. Writes counts/<D>_pb_counts.npz."""
import os, sys, joblib, numpy as np, pandas as pd
B = "__BENCH_ROOT__"
sys.path.insert(0, f"{B}/stim_atac")
from prep import metacell_rows, SNAP, DS
OUT = f"{B}/stim_de/counts"

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for d in DS:
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units.tsv", sep="\t", keep_default_na=False)
        f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
        pbs = sorted(set(U.pseudobulk) | {q for s in U.ctrl_all for q in s.split("|")})
        members = {p: f["pseudobulk_records"][p]["cluster_ids"][f"{d}.MetaCell"] for p in pbs}
        mcs = sorted({m for p in pbs for m in members[p]})
        TEST = os.environ.get("STIM_FOLD") == "test"     # held-out peaks instead of training-fold
        cols = np.sort(pd.read_csv(f"{B}/bench/{d}_{'test' if TEST else 'train'}_peaks.tsv", sep="\t").pid.unique())
        M = pd.DataFrame(metacell_rows(d, mcs, cols), index=mcs)
        C = np.stack([M.loc[members[p]].values.sum(0) for p in pbs]).astype(np.float32)
        np.savez_compressed(f"{OUT}/{d}_pb_counts{'_test' if TEST else ''}.npz", pseudobulk=np.array(pbs), peaks=cols.astype(str), counts=C)
        tot = C.sum(1); pc = np.median(C, 0)
        print(d, len(pbs), "pseudobulks", len(cols), "peaks | fragments in scored peaks per pseudobulk, median", int(np.median(tot)),
              "| per-peak median count (median over pseudobulks): quantiles 10/25/50/75/90",
              np.percentile(pc, [10, 25, 50, 75, 90]).round(1), flush=True)
