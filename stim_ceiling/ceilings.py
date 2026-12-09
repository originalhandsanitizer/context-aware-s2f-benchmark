"""Split-half ceilings for the stimulation benchmark (training-fold genes / peaks), per unit = dataset x cell class x
stimulated group, with its matched control group(s).

  absolute (panels a, figs 3/5): stimulated side only. Split the unit's stimulated replicates in two, one profile
           (log1p CPM) per half, Pearson between halves, Spearman-Brown corrected.
  LFC      (panels b, figs 4/6): split stimulated AND control replicates, independently;
           LFC_A = half-A stimulated vs half-A control, LFC_B likewise; Pearson(LFC_A, LFC_B), Spearman-Brown corrected.
  control reliability: split-half of the control profile alone (absolute), Spearman-Brown corrected.
  Every number is the median over 100 random splits.

Replicates, two versions:
  donor     biological replicates. Each metacell is assigned to its majority donor and kept only if >= 90% of its
            cells come from that donor. Only meaningful where each side has >= 4 donors (flagged).
  metacell  cell-disjoint metacells as the unit of resampling: a technical (cell-sampling) ceiling that ignores
            animal-to-animal variation; available everywhere, but it is an upper bound on the biological ceiling.
Metacell labels: a metacell belongs to (class, group, side) if it sits only in pseudobulks of that side and has
a unique class and group (bench/prep_hard.units_for), the same labels the benchmark units come from.
Model: unit-level Bolero r against the full-depth unit profile (all unit metacells): absolute = mean predicted CPM over
the unit's held-out pseudobulks; LFC = that vs the mean prediction over its control pseudobulks.
"""
import os, sys, collections, h5py, numpy as np, pandas as pd, anndata as ad, importlib.util

B = "__BENCH_ROOT__"
sys.path.insert(0, f"{B}/bench")
from prep_hard import units_for
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
OUT = f"{B}/stim_ceiling"
DS = ["KA", "EE", "Fear", "Stress", "MultipleSclerosis"]
NSPLIT, MINREP, EXPR = 100, 4, 20.0
sb = lambda r: 2 * r / (1 + r)
CTRL = {"KA": ["PBS"], "EE": ["Ctrl"], "MultipleSclerosis": ["Ctrl"]}


def matched_control(d, g):
    if d == "Fear":
        return [g.replace("_Trap", "_Neg")]
    if d == "Stress":
        return [g.replace("Restraint", "Handling")]
    return CTRL[d]


def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def score_module(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(os.path.dirname(path)), path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def read_rows(path, names, cols=None, totals=False):
    """metacell rows (dense) for the given columns; optionally the full-row totals (library size)"""
    x = ad.read_h5ad(path, backed="r"); idx = {m: i for i, m in enumerate(x.obs_names)}; x.file.close()
    rows = np.array([idx[m] for m in names]); order = np.argsort(rows)
    out = np.zeros((len(rows), len(cols)), np.float64); tot = np.zeros(len(rows))
    with h5py.File(path, "r") as h:
        X = h["X"]; rs = rows[order]
        for s in range(0, len(rs), 32):
            blk = X[rs[s]:rs[min(s + 31, len(rs) - 1)] + 1]
            for j in range(s, min(s + 32, len(rs))):
                r = blk[rs[j] - rs[s]]
                out[order[j]] = r[cols]; tot[order[j]] = r.sum()
    return out, tot


def profile(C, tot, ix):
    return C[ix].sum(0) / tot[ix].sum() * 1e6                           # CPM


def splits(groups, rng):
    """random halves of replicate groups (list of index arrays) -> two index arrays"""
    p = rng.permutation(len(groups)); h = len(p) // 2
    return np.concatenate([groups[i] for i in p[:h]]), np.concatenate([groups[i] for i in p[h:]])


def ceilings(C, tot, sg, cg, expr):
    """sg, cg: lists of index arrays (replicates) for the stimulated and the control side"""
    rng = np.random.default_rng(0); a, l, le, c = [], [], [], []
    for _ in range(NSPLIT):
        s1, s2 = splits(sg, rng); c1, c2 = splits(cg, rng)
        S1, S2, C1, C2 = (profile(C, tot, i) for i in (s1, s2, c1, c2))
        a.append(sb(corr(np.log1p(S1), np.log1p(S2)))); c.append(sb(corr(np.log1p(C1), np.log1p(C2))))
        L1, L2 = np.log2((S1 + 1) / (C1 + 1)), np.log2((S2 + 1) / (C2 + 1))
        l.append(sb(corr(L1, L2))); le.append(sb(corr(L1[expr], L2[expr])))
    return dict(ceil_abs=np.nanmedian(a), ceil_lfc=np.nanmedian(l), ceil_lfc_expr=np.nanmedian(le), ctrl_reliability=np.nanmedian(c))


def main():
    rows = []
    for mod, sdir in (("RNA", "stim_rna"), ("ATAC", "stim_atac")):
        sc = score_module(f"{B}/{sdir}/score.py")
        for d in DS:
            f, units, _, _ = units_for(d)
            lab = collections.defaultdict(list)
            for u in units:
                lab[(u["cls"], u["grp"], u["is_ctrl"])] += u["metacells"]
            cell = ad.read_h5ad(f"{SNAP}/metacell/adata/metadata_and_coords/{d}.cell.h5ad", backed="r").obs[["meta_cell", "donor"]].dropna()
            dn = cell.groupby("meta_cell", observed=True).donor.agg(lambda x: (x.value_counts().index[0], x.value_counts(normalize=True).iloc[0]))
            ndon = cell.groupby("meta_cell", observed=True).donor.agg(lambda x: set(x))
            U, T, pred = sc.load(d, "train")
            feats = T["genes"]
            mcs = sorted({m for v in lab.values() for m in v})
            if mod == "RNA":
                path = f"{SNAP}/metacell/adata/gene/{d}.meta_cell.gene_count.h5ad"
                var = ad.read_h5ad(path, backed="r").var_names.str.split(".").str[0]
                pos = pd.Series(np.arange(len(var)), index=var); cols = pos.loc[feats].values
            else:
                path = f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad"; cols = feats.astype(int)
            Cm, totm = read_rows(path, mcs, cols)
            if mod == "ATAC":
                totm = None
            mi = {m: i for i, m in enumerate(mcs)}
            Cm_tot = totm if totm is not None else Cm.sum(1)
            for (k, g), uu in U.groupby(["cls", "group"]):
                sm = lab.get((k, g, False), []); cm = sum((lab.get((k, c, True), []) for c in matched_control(d, g)), [])
                cm = [m for m in cm if m in mi]; sm = [m for m in sm if m in mi]
                if len(sm) < 2 or len(cm) < 2:
                    continue
                S_full, C_full = profile(Cm, Cm_tot, [mi[m] for m in sm]), profile(Cm, Cm_tot, [mi[m] for m in cm])
                expr = C_full >= EXPR
                row = dict(modality=mod, dataset=d, cls=k, group=g, n_metacells_stim=len(sm), n_metacells_ctrl=len(cm),
                           n_donors_stim=len(set().union(*[ndon.get(m, set()) for m in sm])), n_donors_ctrl=len(set().union(*[ndon.get(m, set()) for m in cm])))
                # metacell-level (technical) ceilings
                row.update({f"mc_{a}": b for a, b in ceilings(Cm, Cm_tot, [np.array([mi[m]]) for m in sm], [np.array([mi[m]]) for m in cm], expr).items()})
                # donor-level (biological) ceilings
                def by_donor(ms):
                    gr = collections.defaultdict(list)
                    for m in ms:
                        if m not in dn.index: continue
                        dd, pur = dn[m]
                        if pur >= 0.9: gr[dd].append(mi[m])
                    return [np.array(v) for v in gr.values()]
                sd, cd = by_donor(sm), by_donor(cm)
                row.update(pure_donors_stim=len(sd), pure_donors_ctrl=len(cd))
                if len(sd) >= 2 and len(cd) >= 2:
                    row.update({f"donor_{a}": b for a, b in ceilings(Cm, Cm_tot, sd, cd, expr).items()})
                row["donor_ok"] = len(sd) >= MINREP and len(cd) >= MINREP
                # model, unit level, against the full-depth unit profile
                ps = [p for p in uu.pseudobulk if p in pred.columns]
                ctrl = sorted({q for s in uu.ctrl_pred for q in s.split("|") if q in pred.columns})
                if ps and ctrl:
                    P = np.clip(pred[ps].values, 0, None).mean(1); Pc = np.clip(pred[ctrl].values, 0, None).mean(1)
                    Lo, Lp = np.log2((S_full + 1) / (C_full + 1)), np.log2((P + 1) / (Pc + 1))
                    row.update(model_abs=corr(np.log1p(P), np.log1p(S_full)), copy_abs=corr(np.log1p(C_full), np.log1p(S_full)),
                               model_lfc=corr(Lp, Lo), model_lfc_expr=corr(Lp[expr], Lo[expr]))
                rows.append(row)
            print(mod, d, "units", sum(1 for r in rows if r["modality"] == mod and r["dataset"] == d), flush=True)
    t = pd.DataFrame(rows)
    for lev in ("mc", "donor"):
        for m, c in (("abs", "ceil_abs"), ("lfc", "ceil_lfc"), ("lfc_expr", "ceil_lfc_expr")):
            if f"{lev}_{c}" in t:
                t[f"{lev}_frac_{m}"] = t[f"model_{m}"] / np.sqrt(t[f"{lev}_{c}"].where(t[f"{lev}_{c}"] > 0))
    t.to_csv(f"{OUT}/ceilings_units.tsv", sep="\t", index=False, float_format="%.4f")
    cols = ["n_metacells_stim", "n_donors_stim", "n_donors_ctrl", "pure_donors_stim", "pure_donors_ctrl",
            "mc_ceil_abs", "mc_ceil_lfc", "mc_ceil_lfc_expr", "mc_ctrl_reliability", "model_abs", "copy_abs", "model_lfc", "model_lfc_expr",
            "mc_frac_abs", "mc_frac_lfc_expr"] + [c for c in ("donor_ceil_abs", "donor_ceil_lfc", "donor_ceil_lfc_expr", "donor_ctrl_reliability", "donor_frac_lfc_expr") if c in t]
    s = t.groupby(["modality", "dataset"])[cols].median()
    s["units"] = t.groupby(["modality", "dataset"]).size(); s["units_donor_ok"] = t.groupby(["modality", "dataset"]).donor_ok.sum()
    s.to_csv(f"{OUT}/ceilings_summary.tsv", sep="\t", float_format="%.3f")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(s.round(3).T.to_string())


if __name__ == "__main__":
    main()
