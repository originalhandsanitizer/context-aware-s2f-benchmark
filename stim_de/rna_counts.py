"""Raw UMI counts per pseudobulk on the training-fold scored genes (held-out stimulated pseudobulks and all their
matched control pseudobulks): metacell gene counts summed over each pseudobulk's metacells. Writes
counts/<D>_pb_counts_RNA.npz (counts, and the full library size per pseudobulk)."""
import os, sys, joblib, numpy as np, pandas as pd, anndata as ad
B = "__BENCH_ROOT__"
sys.path.insert(0, f"{B}/stim_ceiling")
from ceilings import read_rows, SNAP, DS
OUT = f"{B}/stim_de/counts"

if __name__ == "__main__":
    for d in DS:
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units.tsv", sep="\t", keep_default_na=False)
        f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
        pbs = sorted(set(U.pseudobulk) | {q for s in U.ctrl_all for q in s.split("|")})
        members = {p: f["pseudobulk_records"][p]["cluster_ids"][f"{d}.MetaCell"] for p in pbs}
        mcs = sorted({m for p in pbs for m in members[p]})
        TEST = os.environ.get("STIM_FOLD") == "test"     # held-out genes instead of training-fold
        genes = np.load(f"{B}/stim_rna/sets/{d}_truth{'' if TEST else '_train'}.npz", allow_pickle=True)["genes"].astype(str)
        path = f"{SNAP}/metacell/adata/gene/{d}.meta_cell.gene_count.h5ad"
        var = ad.read_h5ad(path, backed="r").var_names.str.split(".").str[0]
        cols = pd.Series(np.arange(len(var)), index=var).loc[genes].values
        Cm, tot = read_rows(path, mcs, cols)
        mi = {m: i for i, m in enumerate(mcs)}
        C = np.stack([Cm[[mi[m] for m in members[p]]].sum(0) for p in pbs]).astype(np.float32)
        L = np.array([tot[[mi[m] for m in members[p]]].sum() for p in pbs])
        np.savez_compressed(f"{OUT}/{d}_pb_counts_RNA{'_test' if TEST else ''}.npz", pseudobulk=np.array(pbs), peaks=genes, counts=C, libsize=L)
        print(d, len(pbs), "pseudobulks", len(genes), "genes | UMI per pseudobulk, median", int(np.median(L)),
              "| per-gene median count, quantiles 10/25/50/75/90", np.percentile(np.median(C, 0), [10, 25, 50, 75, 90]).round(1), flush=True)
