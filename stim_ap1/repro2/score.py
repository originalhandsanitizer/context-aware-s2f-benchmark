"""Score the paper-protocol reproduction and its ablations with the paper's metrics.

Predicted effect per arm (raw expected insertions per peak, the run's `raw`), averaged over the arm's states first:
  paper      grid, AP-1 low vs high (the paper's pair), DNA-only          <- the paper's own recipe
  dial_ref   AP-1 low vs high, reference track on
  meas_*     controls: own AP-1 -> the stimulated group's AP-1
  emb_*      stimulated group's embedding (AP-1 held at control) vs control embedding (own AP-1)
  ours_*     stimulated group's embedding + own AP-1 vs control embedding + own AP-1
  borzoi_*   Borzoi10M (no AP-1 input): stimulated vs control embedding
effect = log2((hi + 1e-5) / (lo + 1e-5)) after quantile normalisation of the pair for the three hippocampal paradigms,
none for the two visual ones (Methods). Mouse VIS has three control pseudobulks: their raw predictions are averaged
(the per-pseudobulk paper arm is also reported).
GT: 'paper' = the authors' DESeq2 table (sign flipped to stimulated / control); 'real' = repro2/<P>/gt_real.tsv
(stimulated vs the real control group; Fear / EE / Stress). DARs = padj < 0.05 and |log2FC| > 0.5 (Stress: no cutoff).
Metrics: r on DARs; odds ratio of predicted vs observed direction on DARs; average precision for the up DARs among all
kept peaks (score = predicted effect). Motif scan baseline (Methods): MA0476.2 hit (motifmatchr, p = 5e-5; public
standard/motif_scan) as the predicted 'up' (odds ratio) and as the score (AP).
"""
import glob, json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
B = "__BENCH_ROOT__"
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
R2 = f"{B}/stim_ap1/repro2"
import importlib.util
spec = importlib.util.spec_from_file_location("prep", f"{R2}/prep.py"); prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
HIPPO = {"Fear", "EE", "Stress"}
PAPER = {"Fear": dict(r=0.78, n_dar=4858, up=3293, down=1565, or_fold=7.9, ap_fold=3.8), "Stress": dict(or_fold=28.9, ap_fold=5.4),
         "EE": dict(or_fold=18.4, ap_fold=4.4), "MouseVIS": dict(or_fold=7.7, ap_fold=4.3), "HumanV1": dict(or_fold=6.9, ap_fold=4.1)}


def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def odds_ratio(p, o):
    a, dd = np.sum((p > 0) & (o > 0)), np.sum((p <= 0) & (o < 0)); b, c = np.sum((p > 0) & (o < 0)), np.sum((p <= 0) & (o > 0))
    return (a * dd) / (b * c) if b * c > 0 else (a + .5) * (dd + .5) / ((b + .5) * (c + .5))


def qnorm(a, b):
    ref = (np.sort(a) + np.sort(b)) / 2
    return ref[np.argsort(np.argsort(a))], ref[np.argsort(np.argsort(b))]


def load(p, arm, ref):
    parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{R2}/{p}/out/{arm}_{ref}_*.npz"))]
    if not parts:
        return None
    return pd.DataFrame(np.concatenate([x["raw"] for x in parts], 1), index=parts[0]["gene_id"].astype(str),
                        columns=np.concatenate([x["names"] for x in parts]))


def effect(p, hi, lo):
    h, l = hi.values.astype(float), lo.values.astype(float)
    if p in HIPPO:
        h, l = qnorm(h, l)
    return pd.Series(np.log2((h + 1e-5) / (l + 1e-5)), index=hi.index)


def arms(p, design):
    lo, hi = prep.P[p]["dial"]; out = {}
    g = load(p, "grid", "dna"); dr = load(p, "dial_ref", "ref")
    cp = design["ctrl_paper"]
    if g is not None:
        m = lambda v, cs: g[[f"{c}@{v:g}" for c in cs]].mean(1)
        out["paper"] = effect(p, m(hi, cp), m(lo, cp))
        if len(cp) > 1:
            for c in cp: out[f"paper[{c.split('+')[-1]}]"] = effect(p, m(hi, [c]), m(lo, [c]))
        for v in prep.GRID:
            if v > lo: out[f"grid_{v:g}"] = effect(p, m(v, cp), m(lo, cp))
    if dr is not None:
        out["dial_ref"] = effect(p, dr[[f"{c}@{hi:g}" for c in cp]].mean(1), dr[[f"{c}@{lo:g}" for c in cp]].mean(1))
    for ref in ("dna", "ref"):
        own, meas, emb, ours, bz = (load(p, a, ref) for a in ("own", "meas", "emb", "ours", "borzoi"))
        ctrl, stim = design["ctrl"], design["stim"]
        if own is not None and meas is not None:
            out[f"meas_{ref}"] = effect(p, meas.mean(1), own.mean(1))
        if own is not None and emb is not None:
            out[f"emb_{ref}"] = effect(p, emb.mean(1), own.mean(1))
        if own is not None and ours is not None:
            out[f"ours_{ref}"] = effect(p, ours.mean(1), own.mean(1))
        if bz is not None:
            out[f"borzoi_{ref}"] = effect(p, bz[[f"{s}@none" for s in stim]].mean(1), bz[[f"{c}@none" for c in ctrl]].mean(1))
    return out


def gts(p, cfg):
    t = pd.read_feather(f"{SNAP}/diff_analysis/{cfg['table']}.feather"); t = t[t.baseMean > t.baseMean.quantile(cfg["q"])]
    G = {"paper": pd.DataFrame({"lfc": -t.log2FoldChange.values, "padj": t.padj.values}, index=t.gene.astype(str).values)}
    try:
        r = pd.read_csv(f"{R2}/{p}/gt_real.tsv", sep="\t").set_index("pid")
        G["real"] = pd.DataFrame({"lfc": r.log2FoldChange, "padj": r.padj})
    except FileNotFoundError:
        pass
    return G


def main():
    rows = []
    for p, cfg in prep.P.items():
        design = json.load(open(f"{R2}/{p}/design.json")); A = arms(p, design)
        if not A: continue
        motif = pd.read_feather(f"{SNAP}/motif_scan/{cfg['d']}.JASPAR_motif_hit.feather")["MA0476.2"]
        for gname, G in gts(p, cfg).items():
            G = G.dropna(subset=["lfc"]); G["padj"] = G.padj.fillna(1)
            sig = (G.padj < 0.05) & (G.lfc.abs() > cfg["cut"]); up = sig & (G.lfc > 0)
            mo = motif.reindex(G.index).fillna(False).values.astype(bool)
            base = dict(paradigm=p, gt=gname, peaks=len(G), dars=int(sig.sum()), up=int(up.sum()), down=int((sig & (G.lfc < 0)).sum()),
                        motif_or=odds_ratio(np.where(mo[sig], 1, -1), G.lfc[sig].values) if sig.sum() >= 10 else np.nan,
                        motif_ap=average_precision_score(up, mo.astype(float)) if up.sum() >= 5 else np.nan)
            for a, e in A.items():
                e = e.reindex(G.index)
                ok = e.notna().values
                s_ = sig.values & ok
                row = dict(base, arm=a, r_dar=corr(e.values[s_], G.lfc.values[s_]), r_all=corr(e.values[ok], G.lfc.values[ok]),
                           odds_ratio=odds_ratio(e.values[s_], G.lfc.values[s_]) if s_.sum() >= 10 else np.nan,
                           ap=average_precision_score(up.values[ok], e.values[ok]) if up.values[ok].sum() >= 5 else np.nan)
                row["or_fold"] = row["odds_ratio"] / row["motif_or"] if row["motif_or"] else np.nan   # no DARs -> NaN
                row["ap_fold"] = row["ap"] / row["motif_ap"] if row["motif_ap"] else np.nan
                rows.append(row)
    T = pd.DataFrame(rows); T.to_csv(f"{R2}/scores.tsv", sep="\t", index=False, float_format="%.4g")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    show = T[~T.arm.str.startswith("grid_")][["paradigm", "gt", "arm", "dars", "r_dar", "odds_ratio", "or_fold", "ap", "ap_fold", "motif_or", "motif_ap"]]
    print(show.round(3).to_string(index=False))
    print("\npaper (Fig. 4b/c):", json.dumps(PAPER))


if __name__ == "__main__":
    main()
