"""One pseudobulk list for every stimulation figure: stim_rna/sets/<D>_units_canon.tsv

Starts from <D>_units.tsv (the 779 metacell-disjoint stimulated pseudobulks with a matched control class; two-side
mixed pseudobulks already removed) and applies two more rules on both sides:
  1. single condition: drop any pseudobulk whose metacells span more than one ExpGroup (majority label of each metacell)
  2. control side metacell-disjoint: per (cell class, control group), the largest subset of control pseudobulks that
     share no metacell (greedy over fixed-seed random orders), restricted to single-condition controls
ctrl_all becomes that canonical control list (joined by |); ctrl_pred (the <= 4 controls whose Bolero predictions
exist, model inputs only) is kept as is; orig_row keeps the row number in <D>_units.tsv so the truth arrays still align.
"""
import sys, joblib, numpy as np, pandas as pd, anndata as ad
B = "__BENCH_ROOT__"
sys.path.insert(0, f"{B}/state_viz"); sys.path.insert(0, f"{B}/bench")
from state_viz import SNAP, DS, LAB, CTRL, matched


def independent_set(sets, cands, seed_count=30):
    def greedy(order):
        used, keep = set(), []
        for p in order:
            if not (sets[p] & used): keep.append(p); used |= sets[p]
        return keep
    deg = {p: sum(1 for q in cands if q != p and sets[p] & sets[q]) for p in cands}
    orders = [sorted(cands, key=lambda p: (deg[p], len(sets[p]), p))]
    orders += [list(np.random.default_rng(s).permutation(cands)) for s in range(seed_count)]
    return sorted(max((greedy(o) for o in orders), key=len))


def main():
    summary = []
    for d in DS:
        f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib"); pre = f"{d}.MetaCell"
        a = f["pseudobulk_annot"]; cc, gc = a.columns[0], a.columns[1]
        mixed = set(open(f"{B}/bench/{d}_mixed_pb.txt").read().split()); a = a[~a.index.isin(mixed)]
        sets = {p: set(f["pseudobulk_records"][p]["cluster_ids"][pre]) for p in a.index}
        o = ad.read_h5ad(f"{SNAP}/metacell/adata/metadata_and_coords/{d}.cell.h5ad", backed="r").obs[["meta_cell", "ExpGroup"]].dropna()
        mc_grp = o.groupby("meta_cell", observed=True).ExpGroup.agg(lambda x: x.value_counts().index[0])
        single = {p: len({mc_grp.get(m, "?") for m in sets[p]}) == 1 for p in a.index}
        ctl = a[gc].isin(CTRL[d])
        canon_ctrl = {}
        for (k, g), sub in a[ctl].groupby([cc, gc]):
            ids = [p for p in sub.index if single[p]]
            canon_ctrl[(k, g)] = independent_set(sets, ids) if ids else []
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units.tsv", sep="\t", keep_default_na=False)
        U["orig_row"] = np.arange(len(U))
        keep = U.pseudobulk.map(lambda p: single.get(p, False))
        U = U[keep].copy()
        U["ctrl_all"] = [ "|".join(sum((canon_ctrl.get((r.cls, g), []) for g in matched(d, r.group)), [])) for r in U.itertuples()]
        U["n_ctrl"] = U.ctrl_all.map(lambda s: len(s.split("|")) if s else 0)
        U = U[U.n_ctrl >= 2]
        U.to_csv(f"{B}/stim_rna/sets/{d}_units_canon.tsv", sep="\t", index=False)
        n_ctrl_all = len({q for s in U.ctrl_all for q in s.split("|")})
        summary.append(dict(dataset=LAB[d], stim_before=int(keep.size), stim_multi_group_dropped=int((~keep).sum()), stim_canon=len(U),
                            ctrl_candidates=int(ctl.sum()), ctrl_canon=n_ctrl_all))
        print(d, "done", flush=True)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
