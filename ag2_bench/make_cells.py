"""Optional arm: cells for AG2 expression conditioning (up to 256 cells per cell type, raw UMI counts).

Needs the per-cell RNA counts of NeurIPS BMMC, which are not on disk yet (Bolero's release only has metacell sums):
  GEO GSE194122, GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad.gz (2.9 GB), download with
  curl -o cells/GSE194122_multiome.h5ad.gz https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194122/suppl/GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad.gz && gunzip cells/GSE194122_multiome.h5ad.gz
Cells: members of the metacells of the clean pseudobulks (bmmc_fold3/records_clean), with the cell's own label equal to
the pseudobulk's cell type and inside Scooby's cell set; 256 drawn at random per cell type (seed 0).
Output: cells/<celltype>.h5ad (X = integer counts, var_names = Ensembl ids), used by run_ag2.py --arm cells.
"""
import joblib, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
import ag2_common as C

N = 256


def main():
    src = open(f"{C.B}/bmmc_fold3/infer_fold3.py").read(); i = src.index("SUB2CT = "); ns = {}
    exec(src[i:src.index("}", i) + 1], ns); SUB2CT = ns["SUB2CT"]
    rec = joblib.load(f"{C.B}/bmmc_fold3/records_clean.cov5000000.joblib")
    mc_ct = {}
    for pid, r in rec["pseudobulk_records"].items():
        ct = SUB2CT.get(rec["pseudobulk_annot"].loc[pid, "subclass"])
        for m in list(r["cluster_ids"].values())[0]: mc_ct[m] = ct
    cells = pd.read_pickle(f"{C.B}/bmmc_fold3/cells.pkl")
    cells = cells[cells.in_scooby & cells.mc.isin(mc_ct)]; cells = cells[cells["sub"].map(SUB2CT) == cells.mc.map(mc_ct)]
    cells["ct"] = cells.mc.map(mc_ct)
    a = ad.read_h5ad(f"{C.R}/cells/GSE194122_multiome.h5ad", backed="r")
    print(a); print(a.obs_names[:3].tolist(), cells.index[:3].tolist())
    # GEO names cells "<barcode>-<n>-<batch>" (e.g. ACGTTACAGGCATTAC-4-s2d1); cells.pkl uses "<batch>+<barcode>-1"
    key = pd.Index([f"{b}+{x.split('-')[0]}-1" for x, b in zip(a.obs_names, a.obs["batch"].astype(str))]); assert key.is_unique
    pos = pd.Series(np.arange(a.n_obs), index=key); hit = cells.index.isin(key)
    print(f"cells wanted {len(cells)}, found in the GEO file {int(hit.sum())}"); assert hit.mean() > 0.95, "barcode naming differs: fix the key above"
    cells = cells[hit]; gex = (a.var["feature_types"] == "GEX").values; gid = a.var["gene_id"].astype(str).str.split(".").str[0].values
    ok = gex & pd.Series(gid).str.match(r"^ENSG[0-9]{11}$").values & ~pd.Series(gid).duplicated().values
    rng = np.random.default_rng(0)
    for ct in C.CT:
        ix = cells.index[cells.ct == ct]; ix = rng.choice(ix, N, replace=False) if len(ix) > N else ix
        rows = np.sort(pos[ix].values); X = a[rows].layers["counts"] if "counts" in a.layers else a[rows].X
        X = sp.csr_matrix(X)[:, np.where(ok)[0]]; assert np.allclose(X.data, np.round(X.data)), "not raw counts"
        o = ad.AnnData(X=sp.csr_matrix(X, dtype=np.int32), obs=pd.DataFrame(index=a.obs_names[rows]), var=pd.DataFrame(index=gid[ok]))
        o.write_h5ad(f"{C.R}/cells/{C.slug(ct)}.h5ad")
        print(f"{ct}: {o.n_obs} cells, {o.n_vars} genes, median UMIs per cell {int(np.median(np.asarray(X.sum(1)).ravel()))}", flush=True)


if __name__ == "__main__":
    main()
