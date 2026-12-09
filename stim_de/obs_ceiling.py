"""Replicate (split-half) ceiling of the observed stimulated profile, per held-out stimulated pseudobulk (UNITS=_canon).
The observed profile is stim_atac's truth: the pseudobulk's metacell counts summed, log1p CPM over all training-fold
scored peaks. Ceiling: split the pseudobulk's metacells at random into two halves, build each half's log1p CPM the same
way, Pearson r between the halves on the panel's peak set; 100 splits, mean r; Spearman-Brown reliability
rel = 2r / (1 + r) (the full-depth profile's reliability); a noiseless prediction reaches at most sqrt(rel).
Peak sets as panel a (fig_a_merged.py): 'all' = the unit's high-coverage peaks (MINC = 10); 'DE' = those also DA
(DESeq2 padj < 0.05, |log2FC| > 1), pseudobulks with < 5 such peaks dropped. Pseudobulks with < 2 metacells: NaN.
RNA (MOD=RNA): the observed profile is stim_rna's truth, log1p CPM of the pseudobulk's gene counts normalised by its
full UMI library; each half is normalised by its own full library the same way; genes = the training-fold scored
genes, high coverage >= MINC UMIs (hicov.py), DE = DESeq2 DEGs.
usage: MOD=ATAC|RNA UNITS=_canon python obs_ceiling.py <dataset>  -> stim_de/obs_ceiling[_RNA]/<dataset>.tsv
"""
import os, sys, joblib, numpy as np, pandas as pd
B = "__BENCH_ROOT__"
sys.path.insert(0, f"{B}/stim_atac"); sys.path.insert(0, f"{B}/stim_de")
from prep import metacell_rows, SNAP
from de_figs import OUT, corr, de_sets
from fig_a_merged import hicov_masks
K, MINC = 100, 10
MOD = os.environ.get("MOD", "ATAC")
TEST = os.environ.get("STIM_FOLD") == "test"                        # held-out DNA


def main(d):
    units = pd.read_csv(f"{B}/stim_rna/sets/{d}_units{os.environ.get('UNITS', '')}.tsv", sep="\t", keep_default_na=False)
    f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
    members = {p: list(f["pseudobulk_records"][p]["cluster_ids"][f"{d}.MetaCell"]) for p in units.pseudobulk}
    mcs = sorted({m for v in members.values() for m in v})
    if MOD == "RNA":
        sys.path.insert(0, f"{B}/stim_ceiling"); import anndata as ad
        from ceilings import read_rows
        feats = np.load(f"{B}/stim_rna/sets/{d}_truth{'' if TEST else '_train'}.npz", allow_pickle=True)["genes"].astype(str)
        path = f"{SNAP}/metacell/adata/gene/{d}.meta_cell.gene_count.h5ad"
        var = ad.read_h5ad(path, backed="r").var_names.str.split(".").str[0]
        Cm, lib = read_rows(path, mcs, pd.Series(np.arange(len(var)), index=var).loc[feats].values)
        Mc = pd.DataFrame(Cm, index=mcs); LIB = pd.Series(lib, index=mcs)
    else:
        cols = np.sort(pd.read_csv(f"{B}/bench/{d}_{'test' if TEST else 'train'}_peaks.tsv", sep="\t").pid.unique()); feats = cols.astype(str)
        Mc = pd.DataFrame(metacell_rows(d, mcs, cols), index=mcs); LIB = None
    HC = hicov_masks(MOD, MINC); DE = de_sets(MOD)
    rng = np.random.default_rng(0); rows = []
    for _, u in units.iterrows():
        ms = members[u.pseudobulk]; X = Mc.loc[ms].values.astype(np.float64)
        m_all = HC[(d, u.cls, u.group)].reindex(feats).fillna(False).values.astype(bool)
        m_de = m_all & np.isin(feats, list(DE.get((d, u.cls, u.group), set())))
        row = dict(dataset=d, pseudobulk=u.pseudobulk, cls=u.cls, group=u.group, n_metacells=len(ms), n_all=int(m_all.sum()), n_de=int(m_de.sum()))
        if len(ms) >= 2:
            rs = {"all": [], "DE": []}
            for _ in range(K):
                o = rng.permutation(len(ms)); h = len(ms) // 2
                A, Bh = X[o[:h]].sum(0), X[o[h:]].sum(0)
                if LIB is None: na, nb = A.sum(), Bh.sum()           # ATAC: CPM over the scored peaks
                else: L = LIB.loc[ms].values; na, nb = L[o[:h]].sum(), L[o[h:]].sum()   # RNA: full UMI library
                la, lb = np.log1p(A / na * 1e6), np.log1p(Bh / nb * 1e6)
                rs["all"].append(corr(la[m_all], lb[m_all]))
                if m_de.sum() >= 5: rs["DE"].append(corr(la[m_de], lb[m_de]))
            for k, v in rs.items():
                if v:
                    r = float(np.nanmean(v)); rel = 2 * r / (1 + r)
                    row.update({f"r_half_{k}": r, f"ceiling_{k}": rel, f"sqrt_ceiling_{k}": float(np.sqrt(max(rel, 0)))})
        rows.append(row)
    od = f"{OUT}/obs_ceiling" + ("_RNA" if MOD == "RNA" else "") + ("_test" if TEST else ""); os.makedirs(od, exist_ok=True)
    T = pd.DataFrame(rows); T.to_csv(f"{od}/{d}.tsv", sep="\t", index=False, float_format="%.4f")
    print(d, len(T), "pseudobulks |", T[[c for c in T.columns if c.startswith(("ceiling", "sqrt"))]].mean().round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
