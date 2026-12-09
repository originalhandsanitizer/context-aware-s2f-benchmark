"""log1p-CPM gene table for our clean BMMC pseudobulks, built exactly like Bolero's released
NeurIPSBMMC+None.cond_pseudobulk.log1pCPM.feather: sum the member metacells' gene counts
(metacell/adata/gene/NeurIPSBMMC.meta_cell.gene_count.h5ad), CPM over all genes, log1p, columns = the released table's genes.
Check first: rebuild all 369 author pseudobulks and compare with the released table."""
import numpy as np, pandas as pd, joblib, anndata as ad
B = "__BENCH_ROOT__"
S = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
F = pd.read_feather(f"{S}/gene_data/NeurIPSBMMC+None.cond_pseudobulk.log1pCPM.feather")
A = ad.read_h5ad(f"{S}/metacell/adata/gene/NeurIPSBMMC.meta_cell.gene_count.h5ad")
X = np.asarray(A.X, dtype=np.float64); cols = A.var_names.get_indexer(F.columns); assert (cols >= 0).all()


def table(records):
    rows = {}
    for pid, r in records.items():
        mem = list(r["cluster_ids"].values())[0]; idx = A.obs_names.get_indexer(mem); assert (idx >= 0).all(), pid
        s = X[idx].sum(0); rows[pid] = np.log1p(s / s.sum() * 1e6)[cols]
    return pd.DataFrame(rows, index=F.columns).T.astype(np.float32)


au = table(joblib.load(f"{B}/bmmc_fold3/records_author.cov5000000.joblib")["pseudobulk_records"]).loc[F.index]
d = np.abs(au.values - F.values)
print("author check: pseudobulks", len(au), "max abs diff", d.max(), "pearson", np.corrcoef(au.values.ravel(), F.values.ravel())[0, 1], flush=True)
cl = table(joblib.load(f"{B}/bmmc_fold3/records_clean.cov5000000.joblib")["pseudobulk_records"])
cl.index.name = None
cl.to_feather(f"{B}/bmmc_fold3/gene/NeurIPSBMMC.clean.cond_pseudobulk.log1pCPM.feather")
print("clean table", cl.shape, "saved", flush=True)
