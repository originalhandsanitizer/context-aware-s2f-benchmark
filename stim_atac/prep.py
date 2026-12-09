"""ATAC counterpart of stim_rna: same 779 metacell-disjoint held-out stimulated pseudobulks, same matched controls,
same Bolero states ('<D>+Control', Borzoi10M). Features are peaks instead of genes.

Peaks (from the earlier bench): D's metacell peak set inside mm10 tiles
  train  Bolero training windows (folds 2-7, overlap-removed; bench/<D>_train_peaks.tsv, mm10_train_tiles_aligned)
  test   Bolero fold1 test windows, every 3rd tile (bench/<D>_test_peaks.tsv, mm10_fold1_tiles_aligned)
Truth: per pseudobulk, metacell peak counts summed over its metacells, as CPM over the scored peak set (log1p).
Copy: mean CPM over all matched control pseudobulks. Writes, per dataset and peak set, a pseudobulk x peak
log1p-CPM table (the role gene_data plays for RNA) and the truth/copy arrays in the stim_rna format.
"""
import os, joblib, h5py, numpy as np, pandas as pd, anndata as ad

B = "__BENCH_ROOT__"
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
OUT = f"{B}/stim_atac/sets"
DS = ["KA", "EE", "Fear", "Stress", "MultipleSclerosis"]


def metacell_rows(d, names, cols):
    path = f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad"
    x = ad.read_h5ad(path, backed="r"); idx = {m: i for i, m in enumerate(x.obs_names)}; x.file.close()
    rows = np.array([idx[m] for m in names]); order = np.argsort(rows); out = np.zeros((len(rows), len(cols)), np.float32)
    with h5py.File(path, "r") as h:
        X = h["X"]; rs = rows[order]
        for s in range(0, len(rs), 64):
            blk = X[rs[s]:rs[min(s + 63, len(rs) - 1)] + 1][:, cols]
            for j in range(s, min(s + 64, len(rs))):
                out[order[j]] = blk[rs[j] - rs[s]]
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    for d in DS:
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units.tsv", sep="\t", keep_default_na=False)
        f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
        pre = f"{d}.MetaCell"
        pbs = sorted(set(U.pseudobulk) | {q for s in U.ctrl_all for q in s.split("|")})
        members = {p: f["pseudobulk_records"][p]["cluster_ids"][pre] for p in pbs}
        mcs = sorted({m for p in pbs for m in members[p]})
        for which in ("train", "test"):
            pk = pd.read_csv(f"{B}/bench/{d}_{which}_peaks.tsv", sep="\t")
            cols = np.sort(pk.pid.unique())
            M = pd.DataFrame(metacell_rows(d, mcs, cols), index=mcs)
            C = np.stack([M.loc[members[p]].values.sum(0) for p in pbs]).astype(np.float64)
            cpm = C / C.sum(1, keepdims=True) * 1e6
            tab = pd.DataFrame(np.log1p(cpm).astype(np.float32), index=pbs, columns=[str(c) for c in cols])
            tab.rename_axis("pseudobulk").reset_index().to_feather(f"{OUT}/{d}_cpm_{which}.feather")
            Y = tab.loc[U.pseudobulk].values
            Bc = np.stack([np.log1p(np.expm1(tab.loc[s.split("|")].values.astype(np.float64)).mean(0)) for s in U.ctrl_all]).astype(np.float32)
            np.savez_compressed(f"{OUT}/{d}_truth_{which}.npz", genes=np.array(tab.columns), pseudobulk=U.pseudobulk.values, truth=Y, copy=Bc)
            print(d, which, "peaks", len(cols), "pseudobulks", len(pbs), flush=True)


if __name__ == "__main__":
    main()
