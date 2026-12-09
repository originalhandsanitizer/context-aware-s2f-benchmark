"""Per-pseudobulk AP-1 (JASPAR MA0478.2) chromVAR deviation, reconstructed from the public per-cell chromVAR files.

The +AP1 model's score file (AP1.chromvar_score.scale.joblib.gz) is not public. The paper: "the z-scaled chromVAR
deviation for MA0478.2 ... supplied as a per-pseudobulk conditioning input", computed from the cross-dataset chromVAR.
The public cross-dataset h5ad is per cell, so per pseudobulk we take the mean over its cells (pseudobulk -> metacells
-> cells via metacell.h5ad uns['meta_cell_to_cells']); a fragment-weighted mean and the within-dataset chromVAR are
kept for comparison. Scaling is decided in ap1_calib.py. Writes stim_ap1/raw/<D>.tsv (one row per pseudobulk of the
full condition record).
"""
import os, sys, joblib, numpy as np, pandas as pd, anndata as ad

B = "__BENCH_ROOT__"
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
MOTIF = "MA0478.2"


def cell_scores(path, cells):
    a = ad.read_h5ad(path, backed="r")
    s = pd.Series(np.asarray(a[:, MOTIF].X).ravel(), index=a.obs_names)
    return s.reindex(cells)


def main(rec):
    """rec = record name (e.g. KA, Zu2023Nature+CB); the cross-dataset chromVAR file is per dataset"""
    d = rec.split("+")[0]
    os.makedirs(f"{B}/stim_ap1/raw", exist_ok=True)
    m = ad.read_h5ad(f"{SNAP}/metacell/adata/metadata_and_coords/{rec}.metacell.h5ad", backed="r")
    m2c = {k: np.asarray(v).astype(str) for k, v in m.uns["meta_cell_to_cells"].items()}
    cobs = ad.read_h5ad(f"{SNAP}/metacell/adata/metadata_and_coords/{rec}.cell.h5ad", backed="r").obs
    nfrag = cobs["n_fragments"].astype(float)
    cross = cell_scores(f"{SNAP}/chromvar/cross_dataset/{d}.h5ad", cobs.index)
    wpath = f"{SNAP}/chromvar/within_dataset/{d}.chromvar.h5ad"
    within = cell_scores(wpath, cobs.index) if os.path.exists(wpath) else None
    f = joblib.load(f"{SNAP}/pseudobulk/condition/{rec}/pseudobulk_records_and_cond.cov5000000.joblib")
    ann = f.get("pseudobulk_annot", pd.DataFrame())
    rows = []
    for p, r in f["pseudobulk_records"].items():
        cells = np.concatenate([m2c[mc] for mc in next(iter(r["cluster_ids"].values()))])
        x = cross.loc[cells].values; w = nfrag.loc[cells].values
        ok = ~np.isnan(x)
        row = dict(pseudobulk=p, n_cells=len(cells), n_cells_scored=int(ok.sum()), ap1_cross_mean=np.nanmean(x),
                   ap1_cross_wmean=np.sum(x[ok] * w[ok]) / np.sum(w[ok]), ap1_cross_median=np.nanmedian(x))
        if within is not None:
            row["ap1_within_mean"] = np.nanmean(within.loc[cells].values)
        rows.append(row)
    t = pd.DataFrame(rows).set_index("pseudobulk")
    t = t.join(ann) if len(ann) else t
    co = f"{SNAP}/pseudobulk/condition/control_only/{rec}.pseudobulk_records_and_cond.cov5000000.joblib"
    t["control_only"] = t.index.isin(list(joblib.load(co)["pseudobulk_records"])) if os.path.exists(co) else False
    t.to_csv(f"{B}/stim_ap1/raw/{rec}.tsv", sep="\t", float_format="%.5f")
    print(rec, t.shape, "cells scored frac", (t.n_cells_scored / t.n_cells).min().round(3), flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(d)
