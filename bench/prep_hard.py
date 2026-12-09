"""Hard-isolated evaluation units for the stimulation datasets.

Bolero's pseudobulks are overlapping neighbourhoods (70-77% of metacells sit in >1 pseudobulk)
with majority-vote labels, and some groups span conditions. Splitting them into halves does not
give independent halves. Here the TRUTH side is rebuilt:

  metacell side    control-side: only in control pseudobulks, no stimulated-group token in its name
                   stim-side:    only in stimulated pseudobulks, no control-group token
                   anything else dropped
  metacell label   class and group taken from the pseudobulks that contain it (must be unique;
                   a group token in the name overrides); ambiguous metacells dropped
  units            within each (class, group): metacells ordered along the first principal axis of
                   their embedding and cut, without reuse, into chunks of >= 5M fragments
                   (a remainder < 2.5M joins the last chunk). Units share no metacell.
  truth            per unit: summed metacell peak counts, scaled to 5M fragments
                   for the fold1 test peaks and for the train-window peaks

Predictions are not touched: scoring reuses the existing per-state predictions, keeping only
Bolero pseudobulks whose metacells all sit on their own side (CLEAN=1).
"""
import collections, numpy as np, pandas as pd, joblib, h5py, anndata as ad
from prep_stim import SNAP, TARGET, CTRL

B = "__BENCH_ROOT__/bench"


def units_for(d):
    f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
    a = f["pseudobulk_annot"]; cc, gc = a.columns[0], a.columns[1]; pre = f"{d}.MetaCell"
    ctl = a[gc].isin(CTRL[d]); allg = set(a[gc])
    mcs = {p: f["pseudobulk_records"][p]["cluster_ids"][pre] for p in a.index}
    inC = {m for p in a.index[ctl] for m in mcs[p]}; inS = {m for p in a.index[~ctl] for m in mcs[p]}
    sg, cg = set(a.loc[~ctl, gc]), set(CTRL[d])
    side = {m: True for m in inC - inS if not any(f"+{s}+" in m for s in sg)}
    side.update({m: False for m in inS - inC if not any(f"+{s}+" in m for s in cg)})
    cls_of, grp_of = collections.defaultdict(set), collections.defaultdict(set)
    for p in a.index:
        for m in mcs[p]:
            cls_of[m].add(a.loc[p, cc]); grp_of[m].add(a.loc[p, gc])
    lab = {}
    for m, s in side.items():
        tok = [g for g in allg if f"+{g}+" in m]
        grp = tok if len(tok) == 1 else sorted(grp_of[m])
        if len(cls_of[m]) == 1 and len(grp) == 1:
            lab[m] = (next(iter(cls_of[m])), grp[0], s)
    E, nfr = f["meta_cell_emb"], f["meta_cell_n_frags"].astype(float)
    units = []
    for (k, g, s), ms in pd.Series(list(lab.values()), index=list(lab)).groupby(lambda m: lab[m]):
        ms = list(ms.index)
        X = E.loc[ms].values
        if len(ms) > 1:
            u, _, _ = np.linalg.svd(X - X.mean(0), full_matrices=False); order = np.argsort(u[:, 0])
        else:
            order = np.array([0])
        ms = [ms[i] for i in order]
        cur, cum = [], 0.0
        chunks = []
        for m in ms:
            cur.append(m); cum += nfr[m]
            if cum >= TARGET:
                chunks.append(cur); cur, cum = [], 0.0
        if cur:
            if chunks and cum < TARGET / 2: chunks[-1] += cur
            else: chunks.append(cur)
        for i, ch in enumerate(chunks):
            units.append({"unit": f"{k}|{g}|{i}", "cls": k, "grp": g, "is_ctrl": s, "metacells": ch,
                          "n_frags": float(nfr[ch].sum())})
    return f, units, len(side), len(lab)


def truth(d, units, nfr, peaks_tsv):
    cols = pd.read_csv(peaks_tsv, sep="\t").sort_values("pid").pid.values
    x = ad.read_h5ad(f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad", backed="r")
    idx = {m: i for i, m in enumerate(x.obs_names)}; x.file.close()
    need = sorted({idx[m] for u in units for m in u["metacells"]})
    with h5py.File(f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad", "r") as h:
        X = h["X"]; M = {}
        for s in range(0, len(need), 64):
            rows = need[s:s + 64]; blk = X[rows[0]:rows[-1] + 1][:, cols]
            for r in rows: M[r] = blk[r - rows[0]]
    T = np.stack([np.sum([M[idx[m]] for m in u["metacells"]], 0) * TARGET / u["n_frags"] for u in units]).astype(np.float32)
    return cols, T


if __name__ == "__main__":
    rows = []
    for d in ["KA", "EE", "MultipleSclerosis", "Fear", "Stress"]:
        f, units, n_side, n_lab = units_for(d)
        joblib.dump(units, f"{B}/{d}_hard_units.joblib")
        meta = dict(names=np.array([u["unit"] for u in units]), cls=np.array([u["cls"] for u in units]).astype(str),
                    grp=np.array([u["grp"] for u in units]).astype(str), is_ctrl=np.array([u["is_ctrl"] for u in units]))
        for tag, pk in [("_hard", f"{B}/{d}_test_peaks.tsv"), ("_train_hard", f"{B}/{d}_train_peaks.tsv")]:
            cols, T = truth(d, units, f["meta_cell_n_frags"], pk)
            np.savez_compressed(f"{B}/{d}_truth{tag}.npz", peak_id=cols, truth=T, **meta)
        n_mc_used = sum(len(u["metacells"]) for u in units)
        rows.append({"dataset": d, "metacells": len(f["meta_cell_emb"]), "one_side": n_side, "labelled": n_lab,
                     "used": n_mc_used, "units": len(units), "ctrl_units": int(meta["is_ctrl"].sum()),
                     "bolero_pseudobulks": len(f["pseudobulk_annot"])})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{B}/hard_units_summary.tsv", sep="\t", index=False)
