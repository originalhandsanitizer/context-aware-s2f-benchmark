"""Fig. 4c metrics on the paper's peak universe (full/<P>: the dataset's peaks inside the held-out test regions, above
the 40th / 60th percentile of total measured accessibility), for the paper arm (control pseudobulk, AP-1 low vs high,
DNA-only) and Borzoi10M (no AP-1 model; stimulated vs control embedding, DNA-only).
Significance from the authors' public tables (they list only padj < 0.05 peaks; peaks absent = non-significant).
Metrics as repro2/score.py: r and odds ratio on DARs; AP of the up DARs among all universe peaks; motif-scan baseline.
With --all: every repro2 arm (paper, grid_*, dial_ref, meas_*, emb_*, ours_*, borzoi_*; see repro2/score.py), on the
universe peaks only (quantile normalisation within them). Writes full/scores.tsv (or full/scores_all.tsv).
"""
import glob, json, numpy as np, pandas as pd, importlib.util
from sklearn.metrics import average_precision_score
R2 = "__BENCH_ROOT__/stim_ap1/repro2"; FU = f"{R2}/full"
spec = importlib.util.spec_from_file_location("sc", f"{R2}/score.py"); sc = importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
SNAP, P = sc.SNAP, sc.prep.P


def load(p, arm):
    parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{FU}/{p}/out/{arm}_dna_*.npz"))]
    if not parts:
        return None
    return pd.DataFrame(np.concatenate([x["raw"] for x in parts], 1), index=parts[0]["gene_id"].astype(str),
                        columns=np.concatenate([x["names"] for x in parts]))


def arms_all(p, design, keep):
    """repro2/score.py arms(), reading full/<P>/out and restricted to the universe peaks"""
    orig = sc.load
    def ld(p_, arm, ref):
        parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{FU}/{p_}/out/{arm}_{ref}_*.npz"))]
        if not parts:
            return None
        D = pd.DataFrame(np.concatenate([x["raw"] for x in parts], 1), index=parts[0]["gene_id"].astype(str),
                         columns=np.concatenate([x["names"] for x in parts]))
        return D.loc[keep]
    sc.load = ld
    try:
        return sc.arms(p, design)
    finally:
        sc.load = orig


def main(all_arms=False):
    rows = []
    for p, cfg in P.items():
        design = json.load(open(f"{R2}/{p}/design.json")); lo, hi = cfg["dial"]
        tot = pd.read_csv(f"{FU}/{p}/total.tsv", sep="\t").set_index("pid")
        t = tot.sum(1); keep = t.index[t > t.quantile(cfg["q"])].astype(str)
        g, bz = load(p, "grid"), load(p, "borzoi")
        A = arms_all(p, design, keep) if all_arms else {}
        if g is not None and not all_arms:
            cp = design["ctrl_paper"]; m = lambda v: g.loc[keep, [f"{c}@{v:g}" for c in cp]].mean(1)
            A["paper"] = sc.effect(p, m(hi), m(lo))
        if bz is not None and not all_arms:
            A["borzoi"] = sc.effect(p, bz.loc[keep, [f"{s}@none" for s in design["stim"]]].mean(1), bz.loc[keep, [f"{c}@none" for c in design["ctrl"]]].mean(1))
        if not A:
            continue
        pub = pd.read_feather(f"{SNAP}/diff_analysis/{cfg['table']}.feather").drop_duplicates("gene").set_index("gene")
        lfc = -pub.log2FoldChange.reindex(keep)
        sig = (pub.padj.reindex(keep).fillna(1) < 0.05) & (lfc.abs() > cfg["cut"]); up = (sig & (lfc > 0)).values
        mo = pd.read_feather(f"{SNAP}/motif_scan/{cfg['d']}.JASPAR_motif_hit.feather")["MA0476.2"].reindex(keep).fillna(False).values.astype(bool)
        s = sig.values; o = lfc.values[s]
        base = dict(paradigm=p, peaks=len(keep), dars=int(s.sum()), up=int(up.sum()), down=int((s & (lfc.values < 0)).sum()),
                    motif_or=sc.odds_ratio(np.where(mo[s], 1, -1), o), motif_ap=average_precision_score(up, mo.astype(float)))
        for a, e in A.items():
            e = e.reindex(keep).values
            r = dict(base, arm=a, r_dar=sc.corr(e[s], o), odds_ratio=sc.odds_ratio(e[s], o), ap=average_precision_score(up, e))
            r["or_fold"] = r["odds_ratio"] / r["motif_or"]; r["ap_fold"] = r["ap"] / r["motif_ap"]
            rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(f"{FU}/scores{'_all' if all_arms else ''}.tsv", sep="\t", index=False, float_format="%.4g")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(T[~T.arm.str.startswith("grid_")].round(3).to_string(index=False))
    print("paper Fig. 4c: OR fold Fear 7.9, Stress 28.9, EE 18.4, MouseVIS 7.7, HumanV1 6.9; AP fold 3.8, 5.4, 4.4, 4.3, 4.1; Fear r 0.78, 4,858 DARs")


if __name__ == "__main__":
    import sys
    main("--all" in sys.argv)
