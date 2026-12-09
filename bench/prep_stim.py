"""Inputs for the within-dataset unseen-state test: the five stimulation datasets whose
Borzoi10M encoders were trained on control pseudobulks only (dataset key '<D>+Control').

per dataset D
  peaks   D's own metacell peak set (h5ad var), kept if fully inside a mm10 FOLD_0 test tile;
          every STRIDE-th tile only, to bound GPU time
  truth   every pseudobulk (control and stimulated): summed peak counts of its metacells,
          scaled to 5M fragments (same target depth as Bolero's tracks)
  states  up to R pseudobulks per (cell class, group), both control and stimulated
          cell input = concat(background embedding, record embedding); no condition terms
          background = mean embedding of the control metacells (ensemble_whitelist), which
          is what p0 was sampled from while training '<D>+Control'
"""
import sys, numpy as np, pandas as pd, joblib, h5py, anndata as ad
from regions import assign_peaks
from prep_hippo import aligned_tiles

B = "__BENCH_ROOT__"
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
STRIDE, R, TARGET = 3, 3, 5_000_000
CTRL = {"KA": ["PBS"], "Stress": ["Handling+0", "Handling+15", "Handling+45", "Handling+180"],
        "EE": ["Ctrl"], "Fear": ["10d_Neg", "24hr_Neg", "48hr_Neg"], "MultipleSclerosis": ["Ctrl"]}


def main(d):
    tiles = aligned_tiles(f"{B}/bench/mm10_fold1_tiles.tsv")
    tiles.to_csv(f"{B}/bench/mm10_fold1_tiles_aligned.tsv", sep="\t", index=False)
    use = tiles.iloc[::STRIDE]

    full = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
    ctrl = joblib.load(f"{SNAP}/pseudobulk/condition/control_only/{d}.pseudobulk_records_and_cond.cov5000000.joblib")
    annot = full["pseudobulk_annot"].copy()
    cls_col, grp_col = annot.columns[0], annot.columns[1]
    annot["is_ctrl"] = annot[grp_col].isin(CTRL[d])
    assert set(annot.index[annot.is_ctrl]) == set(ctrl["pseudobulk_records"]), "control set mismatch"
    prefix = f"{d}.MetaCell"

    # ---- peaks and truth -------------------------------------------------------
    x = ad.read_h5ad(f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad", backed="r")
    v = x.var_names.str.extract(r"^(chr[^:]+):(\d+)-(\d+)$")
    pk = pd.DataFrame({"Chromosome": v[0].values, "Start": v[1].astype(int).values,
                       "End": v[2].astype(int).values, "pid": np.arange(x.shape[1])})
    inside = assign_peaks(use, pk).sort_values("pid")
    inside[["tile", "pid", "Chromosome", "Start", "End"]].to_csv(f"{B}/bench/{d}_test_peaks.tsv", sep="\t", index=False)
    cols = inside.pid.values
    mc_names = list(x.obs_names); x.file.close()
    with h5py.File(f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad", "r") as h:
        X = h["X"]
        M = np.zeros((X.shape[0], len(cols)), np.float32)
        for s in range(0, X.shape[0], 64):          # row blocks, then keep the test columns
            M[s:s + 64] = X[s:s + 64][:, cols]
    mc_idx = {m: i for i, m in enumerate(mc_names)}
    nfr = full["meta_cell_n_frags"]
    names = list(annot.index)
    truth = np.zeros((len(names), len(cols)), np.float32)
    for i, p in enumerate(names):
        mcs = full["pseudobulk_records"][p]["cluster_ids"][prefix]
        truth[i] = M[[mc_idx[m] for m in mcs]].sum(0) * TARGET / float(nfr.loc[mcs].sum())
    np.savez_compressed(f"{B}/bench/{d}_truth.npz", names=np.array(names), peak_id=cols, truth=truth,
                        cls=annot[cls_col].values.astype(str), grp=annot[grp_col].values.astype(str),
                        is_ctrl=annot.is_ctrl.values)

    # ---- states ----------------------------------------------------------------
    wl = list(ctrl["ensemble_whitelist"])
    rng = np.random.default_rng(42)
    bg = list(rng.choice(wl, min(1000, len(wl)), replace=False))
    p0 = full["meta_cell_emb"].loc[bg].values.mean(0)
    pick = (annot.groupby([cls_col, grp_col], observed=True, group_keys=False)
            .apply(lambda g: g.sample(min(R, len(g)), random_state=0)).index.tolist())
    cell = np.stack([np.concatenate([p0, full["pseudobulk_records"][p]["embedding"]]) for p in pick]).astype(np.float32)
    joblib.dump({"names": pick, "cell": cell, "cond": None,
                 "cls": annot.loc[pick, cls_col].values, "grp": annot.loc[pick, grp_col].values,
                 "is_ctrl": annot.loc[pick, "is_ctrl"].values}, f"{B}/bench/{d}_states.joblib")
    print(f"{d}: {len(inside):,} test peaks in {inside.tile.nunique()} tiles | truth {truth.shape} | "
          f"{len(pick)} states ({int(annot.loc[pick,'is_ctrl'].sum())} control)", flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(d)
