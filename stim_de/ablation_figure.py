"""Figures for the step-by-step ablation (ablation_metrics.py), light theme.
Figure 1 (Scooby ED Fig. 5 style): one panel per metric; bars = variants (copy, then each input setting without and
with the reference signal); a component matrix under the bars marks what each variant is given; dashed line = ceiling.
  bar height  profile / change: mean over pseudobulks (units for change) pooled over the five datasets;
              95% CI = cluster bootstrap over units, stratified by dataset (2,000 resamples)
              across: mean over the five datasets of the per-dataset median over peaks
  markers     per-dataset means (EE and Stress hollow: no reproducible stimulation response)
Figure 2: paired one-step contrasts. For each change of a single component, the mean paired difference in the metric
(same pseudobulks / units), 95% cluster-bootstrap CI, and the fraction of units whose mean improved.
Writes stim_de/figures/ablation_{metrics,contrasts}_light.{png,pdf} and stim_de/ablation/{summary,contrasts}.tsv.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.transforms
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import os
B = "__BENCH_ROOT__"; MOD = os.environ.get("MOD", "ATAC"); RNA = MOD == "RNA"
A = f"{B}/stim_de/ablation" + ("_RNA" if RNA else "")
FEAT, FEATS, DA = ("gene", "genes", "DE") if RNA else ("peak", "peaks", "DA"); FIG = f"{B}/stim_de/figures"; SFX = "_RNA" if RNA else ""
TXT, MUTED, GRID = "#1a1a19", "#5f5e5a", "#c8c7c2"
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT, "axes.edgecolor": TXT,
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white"})
DS = os.environ.get("DSETS", "KA,Fear,MultipleSclerosis").split(",")   # EE, Stress left out: no reproducible stimulation response
DLAB = {"MultipleSclerosis": "MS"}
DCOL = {"KA": "#D55E00", "EE": "#009E73", "Fear": "#E69F00", "Stress": "#0072B2", "MultipleSclerosis": "#CC79A7"}
NORESP = {"EE", "Stress"}
# bar order: (variant, ref) ; copy first
INPUTS = [("B10_ctrl", "Bolero-10M", "control", "none"), ("AP1_ctrl_meas", "Bolero-AP1", "control", "measured"),
          ("AP1_ctrl_shuf", "Bolero-AP1", "control", "shuffled"), ("AP1_ctrl_rand", "Bolero-AP1", "control", "random"),
          ("B10_stim", "Bolero-10M", "stimulated", "none"), ("AP1_stim_stim", "Bolero-AP1", "stimulated", "measured"),
          ("AP1_stim_shuf", "Bolero-AP1", "stimulated", "shuffled"), ("AP1_stim_rand", "Bolero-AP1", "stimulated", "random")]
_ALT = "shuf"
_HDR = open(f"{A}/per_pb.tsv").readline().split("\t") if os.path.exists(f"{A}/per_pb.tsv") else []
INPUTS = [i for i in INPUTS if not _HDR or f"{i[0]}|noref|all" in _HDR or f"{i[0]}|ref|all" in _HDR]   # arms that were run
BARS = [("copy", None)] + [(v, r) for v, *_ in INPUTS for r in (False, True)]
C_COPY, C_NOREF, C_REF = "#9b9a97", "#8fb0d8", "#2f5d9a"
NBOOT = 2000
CEIL, DMARK, OWN = "#c0392b", {d: "o" for d in DCOL}, None
# Datasets are told apart by marker shape (open = dataset mean, filled = that dataset's own ceiling). Only fig_metrics is drawn.
GUIDE = os.environ.get("STYLE") == "blog"
if GUIDE:                 # blog colours (fold4/main_figure.py): Bolero plum, light = no reference signal, dark = with it; copy grey
    TXT, MUTED, GRID, CEIL = "#191919", "#666666", "#e0e0e0", "#191919"
    C_COPY, C_NOREF, C_REF = "#BDBDBD", "#CDBBD6", "#8C6A9C"
    DCOL = {d: "#191919" for d in DCOL}; DMARK = {"KA": "o", "Fear": "s", "MultipleSclerosis": "^", "EE": "D", "Stress": "v"}
    plt.rcParams.update({"font.family": "Nimbus Sans", "text.color": TXT, "axes.labelcolor": MUTED, "xtick.color": TXT, "ytick.color": MUTED, "axes.edgecolor": "#b0b0b0"})


def boot_mean(df, col, unit="unit", rng=None):
    """pooled mean over rows; CI from a cluster bootstrap over units within each dataset"""
    d = df[["dataset", unit, col]].dropna()
    if d.empty: return np.nan, np.nan, np.nan
    g = d.groupby(["dataset", unit])[col].agg(["sum", "count"]).reset_index()
    by = {k: x[["sum", "count"]].values for k, x in g.groupby("dataset")}
    est = d[col].mean(); bs = []
    for _ in range(NBOOT):
        s = np.zeros(2)
        for v in by.values(): s += v[rng.integers(0, len(v), len(v))].sum(0)
        bs.append(s[0] / s[1])
    lo, hi = np.percentile(bs, [2.5, 97.5]); return est, lo, hi


def boot_diff(df, a, b, unit="unit", rng=None):
    """mean paired difference b - a over rows with both; cluster bootstrap over units; fraction of units improved"""
    d = df[["dataset", unit, a, b]].dropna().copy(); d["diff"] = d[b] - d[a]
    est, lo, hi = boot_mean(d, "diff", unit, rng)
    um = d.groupby(["dataset", unit])["diff"].mean()
    return est, lo, hi, float((um > 0).mean()), len(d), len(um)


def load():
    P = pd.read_csv(f"{A}/per_pb.tsv", sep="\t"); C = pd.read_csv(f"{A}/change.tsv", sep="\t"); X = pd.read_csv(f"{A}/across.tsv", sep="\t")
    P, C, X = (t[t.dataset.isin(DS)].reset_index(drop=True) for t in (P, C, X))
    ce = pd.concat([pd.read_csv(f"{B}/stim_de/obs_ceiling{SFX}/{d}.tsv", sep="\t") for d in DS])
    P = P.merge(ce[["pseudobulk", "dataset", "sqrt_ceiling_all", "sqrt_ceiling_DE"]], on=["dataset", "pseudobulk"], how="left")
    C["unit"] = C.dataset + "|" + C.cls + "|" + C.group
    W = {}                                           # change: wide table per peak set, one row per unit
    for ps, x in C.groupby("peak_set"):
        w = x.pivot_table(index=["dataset", "unit"], columns=["variant", "ref"], values="model_r")
        w.columns = [f"{v}|{'ref' if r else 'noref'}" for v, r in w.columns]
        w = w.join(x.groupby(["dataset", "unit"]).max_r.first()).reset_index(); W[ps] = w
    for v, r in BARS:                                          # settings not (yet) run -> NaN, drawn as n/a
        if v == "copy": continue
        for m in ("all", "de"):
            if colname(v, r, m) not in P: P[colname(v, r, m)] = np.nan
        for w in W.values():
            if colname(v, r, "change") not in w: w[colname(v, r, "change")] = np.nan
        if colname(v, r, "across") not in X: X[colname(v, r, "across")] = np.nan
    return P, W, X


def colname(v, r, metric):
    if v == "copy": return {"all": "copy_all", "de": "copy_de"}.get(metric)
    return f"{v}|{'ref' if r else 'noref'}" + ({"all": "|all", "de": "|de"}.get(metric, ""))


def summary(P, W, X, rng):
    rows = []
    for metric, title in (("all", f"profile, all high-coverage {FEATS}"), ("de", f"profile, {DA} {FEATS}"), ("change", "change (LFC), unit level"), ("across", "across pseudobulks")):
        for v, r in BARS:
            rec = dict(metric=metric, variant=v, ref=r)
            if metric in ("all", "de"):
                c = colname(v, r, metric); rec["mean"], rec["lo"], rec["hi"] = boot_mean(P, c, rng=rng)
                for d in DS: rec[d] = P.loc[P.dataset == d, c].mean()
            elif metric == "change":
                c = colname(v, r, metric); w = W["hicov"]
                if c in w:
                    rec["mean"], rec["lo"], rec["hi"] = boot_mean(w, c, rng=rng)
                    for d in DS: rec[d] = w.loc[w.dataset == d, c].mean()
            else:
                c = "copy" if v == "copy" else colname(v, r, "across"); x = X.set_index("dataset")
                rec["mean"] = x[c].mean(); rec["lo"] = rec["hi"] = np.nan
                for d in DS: rec[d] = x.loc[d, c]
            rows.append(rec)
    S = pd.DataFrame(rows)
    ceil = {"all": P.sqrt_ceiling_all.mean(), "de": P.dropna(subset=["copy_de"]).sqrt_ceiling_DE.mean(),
            "change": W["hicov"][~W["hicov"].dataset.isin(NORESP)].max_r.mean(), "across": X.ceiling_sqrt.mean()}   # change: EE / Stress ceilings <= 0
    S.to_csv(f"{A}/summary.tsv", sep="\t", index=False, float_format="%.4f")
    return S, ceil


def fig_metrics(S, ceil, DC):
    titles = {"all": f"a  How close is the predicted stimulated state to the measured one? (r across all high-coverage {FEATS}, per stimulated pseudobulk)",
              "de": f"b  {DA} {FEATS} only",
              "change": "c  Change: r(predicted LFC, observed LFC vs matched control), unit level",
              "across": f"d  Across pseudobulks: per-{FEAT} r across the stimulated pseudobulks of a dataset (median over {FEATS})"}
    n = len(BARS); NCT = 2 * sum(st == "control" for _, _, st, _ in INPUTS)   # bars with the control embedding
    x = np.arange(n) + np.array([0] + [1 + i // 2 * 0.35 + (1.0 if i >= NCT else 0) for i in range(n - 1)])   # gap between the embedding groups
    GX = [x[0]] + [(x[1 + 2 * i] + x[2 + 2 * i]) / 2 for i in range(len(INPUTS))]   # group centres and names
    GLAB = ["Copy\ncontrol"] + [f"{'Bolero-10M\n(No AP-1)' if m_ == 'Bolero-10M' else 'Bolero-AP1'}" + {"none": "", "paper's": "\nPreprint's AP-1", "random": "\nrandom AP-1\nin preprint's range [-3, 8]", "shuffled": "\nshuffled reconstructed\nAP-1", "measured": "\nreconstructed AP-1"}[ap]
                                for _, m_, st, ap in INPUTS]
    PAN = os.environ.get("PANELS", "all,de").split(",")                 # default: the two profile panels only
    SLIDE = os.environ.get("SLIDE") == "1"                              # slide version: no caption above, no component table below
    YMIN = float(os.environ.get("YMIN", 0))                             # profile panels: axis shows 0, a break, then YMIN and up
    YLO = YMIN - 0.07 if YMIN > 0 else 0                                # bottom of the axis, labelled "0"
    H = 4.6 * len(PAN) + (0.6 if SLIDE else 4.2); LEGY = 1 - (0.08 if SLIDE else 1.45) / H
    fig = plt.figure(figsize=(17, H))
    gs = (fig.add_gridspec(len(PAN), 1, hspace=0.62, left=0.2, right=0.95, top=1 - 1.15 / H, bottom=1.0 / H) if SLIDE else
          fig.add_gridspec(len(PAN) + 1, 1, height_ratios=[1] * len(PAN) + [0.5], hspace=0.62, left=0.2, right=0.95,
                           top=1 - 2.6 / H, bottom=0.03))
    for i, m in enumerate(PAN):
        ax = fig.add_subplot(gs[i]); s = S[S.metric == m].reset_index(drop=True)
        for j, rr in s.iterrows():
            col = C_COPY if rr.variant == "copy" else (C_REF if rr.ref else C_NOREF)
            if pd.isna(rr["mean"]):
                ax.text(x[j], 0.03, "n/a", ha="center", fontsize=8, color=MUTED); continue
            ax.bar(x[j], rr["mean"], 0.8, color=col, zorder=2)
            if not pd.isna(rr.lo): ax.errorbar(x[j], rr["mean"], yerr=[[max(rr["mean"] - rr.lo, 0)], [max(rr.hi - rr["mean"], 0)]], color=TXT, lw=1, capsize=2, zorder=3)
            y0 = YLO if m in ("all", "de") else 0
            ax.text(x[j], y0 + 0.015 * (1 - y0), f"{rr['mean']:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                    color="white" if rr["mean"] > y0 + 0.08 * (1 - y0) and not (GUIDE and not (rr.ref is True or rr.ref == True) ) else TXT, zorder=5)
            for k, d in enumerate(DS):
                if d in NORESP: continue                        # dots only for datasets with a reproducible response
                if not pd.isna(rr[d]):
                    ax.scatter(x[j], rr[d], s=22 if GUIDE else 18, zorder=6, marker=DMARK[d], facecolor="white" if GUIDE else DCOL[d], edgecolor=DCOL[d], lw=0.9 if GUIDE else 0)
        ax.axhline(ceil[m], color=CEIL, ls="--", lw=1.4, zorder=1)
        ax.text(x[-1] + 0.7, ceil[m] + 0.01, f"ceiling of the bars {ceil[m]:.2f}" + (" (KA, Fear, MS)" if m == "change" else ""),
                color=CEIL, fontsize=8.5, va="bottom", ha="right")
        for d in DS:                                     # each dot dataset's own ceiling, as a marker on the right edge
            if d in NORESP or pd.isna(DC.get((m, d))) or DC[(m, d)] <= 0.05: continue
            ax.scatter(x[-1] + 1.0, DC[(m, d)], marker=DMARK[d] if GUIDE else "<", s=40 if GUIDE else 55, color=DCOL[d], zorder=7, clip_on=False)
        cp = s.loc[0, "mean"]
        if not pd.isna(cp): ax.axhline(cp, color=MUTED if GUIDE else C_COPY, ls=":", lw=1.2, zorder=1)
        ax.set_ylim(min(0, np.nanmin(s[DS].values) - 0.05) if m == "change" else (YLO if m in ("all", "de") else 0), 1.0); ax.set_xlim(x[0] - 0.7, x[-1] + (1.3 if SLIDE else 0.7))   # slide: keep the own-ceiling markers inside the saved crop
        ax.set_xticks(GX); ax.set_xticklabels(GLAB, fontsize=8.5); ax.tick_params(axis="x", length=0)
        tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)   # one label per embedding group
        off = lambda dy: matplotlib.transforms.offset_copy(tr, fig=fig, y=dy, units="points")   # fixed distance under the axis
        for lo_, hi_, lab_ in ((x[1], x[NCT], "Control embedding"), (x[NCT + 1], x[-1], "Stimulated embedding")):
            ax.plot([lo_ - 0.35, hi_ + 0.35], [0, 0], color=TXT, lw=1, transform=off(-47), clip_on=False)
            ax.text((lo_ + hi_) / 2, 0, lab_, ha="center", va="top", fontsize=10, fontweight="bold", transform=off(-52))
        ax.set_title(os.environ.get("TITLE") or (titles[m] if len(PAN) > 1 else titles[m][3:]), loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel("agreement with measured\nstimulated profile (r)" if m in ("all", "de") else "Pearson r")
        ax.grid(axis="y", color=GRID, lw=0.5, alpha=0.6)
        if YMIN > 0 and m in ("all", "de"):                              # axis-break mark: the y axis does not start at 0
            bb = ax.get_position(); W_, H_ = bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()
            tk = np.round(np.arange(YMIN, 1.0001, 0.1), 2); ax.set_yticks([YLO, *tk]); ax.set_yticklabels(["0"] + [f"{t:.1f}" for t in tk])
            dx, dy, y1, gap = 0.09 / W_, 0.045 / H_, (YMIN - 0.035 - YLO) / (1 - YLO), 0.06 / H_   # break between 0 and YMIN
            ax.plot([0, 0], [y1 - gap / 2, y1 + gap / 2], color="white", lw=3, transform=ax.transAxes, clip_on=False, zorder=8)
            for yc in (y1 - gap / 2, y1 + gap / 2):
                ax.plot([-dx, dx], [yc - dy, yc + dy], color=TXT, lw=1.1, transform=ax.transAxes, clip_on=False, zorder=9)
        if i == 0:
            h = [Patch(color=C_COPY, label="copy matched control (no model)"), Patch(color=C_NOREF, label="DNA only (no reference signal)"),
                 Patch(color=C_REF, label="with reference signal"), Line2D([], [], color=CEIL, ls="--", label="ceiling (sqrt split-half)")]
            h += [Line2D([], [], marker=DMARK[d], ls="", markerfacecolor="white" if GUIDE else DCOL[d], markeredgecolor=DCOL[d], label=f"{DLAB.get(d, d)} (dataset mean)")
                  for d in DS if d not in NORESP]
            h += [Line2D([], [], marker="o" if GUIDE else "<", ls="", color=TXT if GUIDE else MUTED, label="that dataset's own ceiling" + (" (filled, right edge)" if GUIDE else ""))]
            fig.legend(handles=h, ncol=5, fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(0.2, LEGY))
    if SLIDE:
        for e in ("png", "pdf"): fig.savefig(f"{FIG}/ablation_metrics{SFX}{os.environ.get('OUTTAG', '')}_light.{e}", dpi=250, bbox_inches="tight", pad_inches=0.12)
        return
    # component matrix
    ax = fig.add_subplot(gs[len(PAN)]); ax.set_xlim(x[0] - 0.7, x[-1] + 0.7); ax.axis("off")
    comp = [("Model", lambda v, r: "" if v == "copy" else ("Bolero-AP1" if v.startswith("AP1") else "Bolero-10M")),
            ("Cell-state embedding", lambda v, r: "" if v == "copy" else ("stimulated" if "_stim" in v else "control")),
            ("AP-1 input", lambda v, r: "" if v == "copy" else dict((i[0], i[3]) for i in INPUTS)[v]),
            ("Reference signal", lambda v, r: "" if v == "copy" else ("●" if r else "○")),
            ]
    for k, (lab, f) in enumerate(comp):
        yy = 0.9 - k * 0.25
        if k == 0: ax.text(x[0], 0.5, "copy\n(observed\ncontrol)", ha="center", va="center", fontsize=8.5)
        ax.text(x[0] - 0.9, yy, lab, ha="right", va="center", fontsize=9.5, fontweight="bold", transform=ax.transData)
        for j, (v, r) in enumerate(BARS):
            t = f(v, r); t = {"Bolero-AP1": "AP1", "Bolero-10M": "10M", "stimulated": "stim", "control": "ctrl", "measured": "meas.",
                              "paper's": "paper's", "random": "random", "shuffled": "shuffled", "none": "–", "observed control": "copy"}.get(t, t)
            ax.text(x[j], yy, t, ha="center", va="center", fontsize=8.5 if lab != "Reference signal" else 11,
                    color=C_REF if (lab == "Reference signal" and r) else TXT)
        ax.plot([x[0] - 0.7, x[-1] + 0.7], [yy - 0.1, yy - 0.1], color=GRID, lw=0.5)
    ax.set_ylim(-0.1, 1.02)
    fig.suptitle(f"Step-by-step ablation of Bolero's stimulation prediction (seen DNA: training-fold {FEATS}; unseen state: {NPB} held-out stimulated pseudobulks of KA, Fear, MS)\n"
                 f"bars = mean over the {NPB} pseudobulks (" + (f"b: the {NPB_DE} with \u2265 5 {DA} {FEATS}; " if "de" in PAN else "") + f"error bar: 95% CI of that mean, bootstrap over units); dots = dataset means; dotted grey = copy baseline\n"
                 "red line = ceiling of the bars (mean over the same pseudobulks of each one's sqrt split-half reliability); \u25c0 = each dot dataset's own ceiling\n"
                 "AP1 = Bolero10M+AP1, 10M = Bolero-10M (no AP-1); ctrl / stim = control / stimulated\n"
                 "shuffled reconstructed AP-1 = the stimulated pseudobulks' reconstructed AP-1 permuted within each dataset; random AP-1 = one draw per stimulated pseudobulk,\n"
                 "uniform on the paper's dial range [-3, 8]; each is the same for control and stimulated emb.", fontsize=11.5, x=0.01, ha="left", y=0.995)
    for e in ("png", "pdf"): fig.savefig(f"{FIG}/ablation_metrics{SFX}{os.environ.get('OUTTAG', '')}_light.{e}", dpi=170)


CONTRASTS = [  # (group, label, (variant_a, ref_a), (variant_b, ref_b))
    ("Reference signal", "Bolero-10M, stimulated emb.: add reference", ("B10_stim", False), ("B10_stim", True)),
    ("Reference signal", "Bolero-AP1, control emb. + Paper's AP-1: add reference", ("AP1_ctrl_paper", False), ("AP1_ctrl_paper", True)),
    ("Reference signal", "Bolero-AP1, stimulated emb. + measured AP-1: add reference", ("AP1_stim_stim", False), ("AP1_stim_stim", True)),
    ("Cell-state embedding", "Bolero-10M: control \u2192 stimulated emb.", ("B10_ctrl", False), ("B10_stim", False)),
    ("Cell-state embedding", "Bolero-AP1 (measured AP-1): control \u2192 stimulated emb.", ("AP1_ctrl_meas", False), ("AP1_stim_stim", False)),
    ("AP-1 input", "control emb.: measured \u2192 Paper's AP-1", ("AP1_ctrl_meas", False), ("AP1_ctrl_paper", False)),
    ("Model", "control emb.: Bolero-10M \u2192 Bolero-AP1 + measured AP-1", ("B10_ctrl", False), ("AP1_ctrl_meas", False)),
    ("Model", "stimulated emb.: Bolero-10M \u2192 Bolero-AP1 + measured AP-1", ("B10_stim", False), ("AP1_stim_stim", False)),
    ("Model vs copy", "copy control \u2192 control emb. + Paper's AP-1 (paper's mode)", ("copy", None), ("AP1_ctrl_paper", False)),
    ("Model vs copy", "copy control \u2192 Bolero-10M, stimulated emb., no reference", ("copy", None), ("B10_stim", False)),
    ("Model vs copy", "copy control \u2192 Bolero-10M, stimulated emb., with reference", ("copy", None), ("B10_stim", True))]


def fig_contrasts(P, W, rng):
    rows = []
    for g, lab, a, b in CONTRASTS:
        for m, df in (("all", P), ("de", P), ("change", W["hicov"])):
            ca, cb = colname(*a, m), colname(*b, m)
            if ca is None or cb is None or ca not in df or cb not in df: rows.append(dict(group=g, label=lab, metric=m)); continue
            est, lo, hi, frac, n, nu = boot_diff(df, ca, cb, rng=rng)
            rows.append(dict(group=g, label=lab, metric=m, diff=est, lo=lo, hi=hi, frac_units_up=frac, n=n, n_units=nu))
    T = pd.DataFrame(rows); T.to_csv(f"{A}/contrasts.tsv", sep="\t", index=False, float_format="%.4f")
    fig, axs = plt.subplots(1, 3, figsize=(17, 8.5), sharey=True)
    labs = [c[1] for c in CONTRASTS]; y = np.arange(len(labs))[::-1]
    for ax, (m, t) in zip(axs, (("all", f"Profile, all high-coverage {FEATS}"), ("de", f"Profile, {DA} {FEATS}"), ("change", "Change (LFC), unit level"))):
        s = T[T.metric == m].set_index("label").reindex(labs)
        for yy, (lab, rr) in zip(y, s.iterrows()):
            if pd.isna(rr.get("diff", np.nan)):
                ax.text(0, yy, "n/a", ha="center", va="center", fontsize=8, color=MUTED); continue
            sig = rr.lo > 0 or rr.hi < 0; col = ("#2e8b57" if rr["diff"] > 0 else "#c0392b") if sig else MUTED
            ax.plot([rr.lo, rr.hi], [yy, yy], color=col, lw=2); ax.scatter(rr["diff"], yy, color=col, s=36, zorder=3)
            ax.text(rr["diff"], yy + 0.22, f"{rr['diff']:+.3f}  ({rr.frac_units_up:.0%} units up)", ha="center", va="bottom", fontsize=7.8, color=col)
        ax.axvline(0, color=TXT, lw=0.8); ax.set_title(t, fontsize=11, fontweight="bold", loc="left"); ax.set_xlabel("paired difference in Pearson r (after − before)")
        ax.grid(axis="x", color=GRID, lw=0.5, alpha=0.6)
        prev = None
        for yy, (g, *_ ) in zip(y, CONTRASTS):
            if g != prev and prev is not None: ax.axhline(yy + 0.5, color=GRID, lw=0.8)
            prev = g
    axs[0].set_yticks(y); axs[0].set_yticklabels(labs, fontsize=9)
    prev = None
    for yy, (g, *_) in zip(y, CONTRASTS):
        if g != prev: axs[0].text(-0.02, yy + 0.38, g, transform=axs[0].get_yaxis_transform(), ha="right", fontsize=9.5, fontweight="bold", color="#2f5d9a")
        prev = g
    fig.suptitle("One component at a time: paired change in r (same pseudobulks / units; 95% CI, cluster bootstrap over units; "
                 f"green / red = CI excludes 0)\nno reference signal unless stated; seen DNA (training-fold {FEATS}), 742 held-out stimulated pseudobulks",
                 fontsize=11.5, x=0.01, ha="left")
    fig.subplots_adjust(left=0.3, right=0.99, top=0.88, bottom=0.08, wspace=0.08)
    for e in ("png", "pdf"): fig.savefig(f"{FIG}/ablation_contrasts{SFX}_light.{e}", dpi=170)
    return T


SHORT = {"B10_ctrl": "10M\nctrl emb.", "B10_stim": "10M\nstim emb.", "AP1_ctrl_rand": "AP1 ctrl emb.\nrandom AP-1", "AP1_ctrl_shuf": "AP1 ctrl emb.\nshuffled AP-1", "AP1_stim_shuf": "AP1 stim emb.\nshuffled AP-1", "AP1_stim_rand": "AP1 stim emb.\nrandom AP-1", "AP1_ctrl_paper": "AP1 ctrl emb.\nPaper's AP-1",
         "AP1_ctrl_meas": "AP1 ctrl emb.\nmeas. AP-1", "AP1_stim_paper": "AP1 stim emb.\nPaper's AP-1", "AP1_stim_stim": "AP1 stim emb.\nmeas. AP-1"}
MTITLE = {"all": f"Profile: r(predicted, observed stimulated), all high-coverage {FEATS}",
          "de": f"Profile: r(predicted, observed stimulated), {DA} {FEATS} only",
          "change": "Change: r(predicted LFC, observed LFC vs matched control), unit level",
          "across": f"Across pseudobulks: per-{FEAT} r across the dataset's stimulated pseudobulks (median over {FEATS})"}


def dataset_ceilings(P, W, X):
    """per-dataset sqrt split-half ceilings, on the same pseudobulks / units / peaks as the bars"""
    C = {}
    for d in DS:
        p = P[P.dataset == d]; w = W["hicov"][W["hicov"].dataset == d]
        C[("all", d)] = p.sqrt_ceiling_all.mean()
        C[("de", d)] = p.dropna(subset=["copy_de"]).sqrt_ceiling_DE.mean() if p.copy_de.notna().any() else np.nan
        C[("change", d)] = w.max_r.mean()
        C[("across", d)] = X.set_index("dataset").loc[d, "ceiling_sqrt"]
    return C


def fig_by_dataset(P, W, X, rng):
    """one figure per metric: one panel per dataset, bars = that dataset's mean (95% CI: bootstrap over its units),
    dashed line = that dataset's own ceiling"""
    C = dataset_ceilings(P, W, X); rows = []
    n = len(BARS); x = np.arange(n) + np.array([0] + [1 + i // 2 * 0.35 for i in range(n - 1)])
    GX = [x[0]] + [(x[1 + 2 * i] + x[2 + 2 * i]) / 2 for i in range(len(INPUTS))]
    GLAB = ["Copy\ncontrol"] + [SHORT[v] for v, *_ in INPUTS]
    for m in ("all", "de", "change", "across"):
        fig, axs = plt.subplots(len(DS), 1, figsize=(13, 3.3 * len(DS) + 1.4), sharex=True)
        for ax, d in zip(axs, DS):
            for j, (v, r) in enumerate(BARS):
                col = C_COPY if v == "copy" else (C_REF if r else C_NOREF)
                if m in ("all", "de"):
                    c = colname(v, r, m); est, lo, hi = boot_mean(P[P.dataset == d], c, rng=rng)
                elif m == "change":
                    c = colname(v, r, m); w = W["hicov"][W["hicov"].dataset == d]
                    est, lo, hi = boot_mean(w, c, rng=rng) if c in w else (np.nan, np.nan, np.nan)
                else:
                    c = "copy" if v == "copy" else colname(v, r, "across"); est = X.set_index("dataset").loc[d, c]; lo = hi = np.nan
                rows.append(dict(metric=m, dataset=d, variant=v, ref=r, mean=est, lo=lo, hi=hi, ceiling=C[(m, d)]))
                if pd.isna(est):
                    ax.text(x[j], 0.03, "n/a", ha="center", fontsize=8, color=MUTED); continue
                ax.bar(x[j], est, 0.8, color=col, zorder=2)
                if not pd.isna(lo): ax.errorbar(x[j], est, yerr=[[max(est - lo, 0)], [max(hi - est, 0)]], color=TXT, lw=1, capsize=2, zorder=3)
                ax.text(x[j], max(est, 0) + (hi - est if not pd.isna(hi) else 0) + 0.015, f"{est:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
            cv = C[(m, d)]
            if not pd.isna(cv) and cv > 0.05:
                ax.axhline(cv, color="#c0392b", ls="--", lw=1.4, zorder=1)
                ax.text((x[0] + x[1]) / 2, cv + 0.012, f"ceiling {cv:.2f}", color="#c0392b", fontsize=9, va="bottom", ha="center", fontweight="bold")
            elif m == "change":
                ax.text(x[-1] + 0.7, 0.9, "no reproducible response (ceiling \u2264 0)", color="#c0392b", fontsize=8.5, va="top", ha="right")
            if all(pd.isna(r_["mean"]) for r_ in rows[-len(BARS):]):
                ax.text(0.5, 0.55, f"no unit has \u2265 5 {DA} {FEATS} (DESeq2 padj < 0.05, |log2FC| > 1, stimulated vs matched control)",
                        transform=ax.transAxes, ha="center", va="center", fontsize=10, color=MUTED)
                for t_ in ax.texts[:]:
                    if t_.get_text() == "n/a": t_.remove()
            cp = rows[-len(BARS)]["mean"]
            if not pd.isna(cp): ax.axhline(cp, color=C_COPY, ls=":", lw=1.2, zorder=1)
            lo_y = min(0, np.nanmin([r_["mean"] for r_ in rows[-len(BARS):]] + [0]) - 0.05)
            ax.set_ylim(lo_y, 1.0); ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
            npb = (P.dataset == d).sum() if m != "change" else (W["hicov"].dataset == d).sum()
            ax.set_ylabel("Pearson r"); ax.grid(axis="y", color=GRID, lw=0.5, alpha=0.6)
            ax.set_title(f"{DLAB.get(d, d)}  ({npb} {'units' if m == 'change' else 'pseudobulks'})", loc="left", fontsize=11, fontweight="bold", color=DCOL[d])
        axs[-1].set_xticks(GX); axs[-1].set_xticklabels(GLAB, fontsize=8.5); axs[-1].tick_params(axis="x", length=0)
        h = [Patch(color=C_COPY, label="copy matched control (no model)"), Patch(color=C_NOREF, label="DNA only (no reference signal)"),
             Patch(color=C_REF, label="with reference signal"), Line2D([], [], color="#c0392b", ls="--", label="ceiling of this dataset (sqrt split-half)"),
             Line2D([], [], color=C_COPY, ls=":", label="copy baseline")]
        fig.legend(handles=h, ncol=5, fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(0.07, 0.965))
        fig.suptitle(f"{MTITLE[m]}, by dataset (seen DNA: training-fold {FEATS}; unseen state: held-out stimulated pseudobulks)\n"
                     + ("bars = dataset mean, error bars = 95% CI (bootstrap over the dataset's units)" if m != "across" else "bars = median over peaks (no CI)"),
                     fontsize=11.5, x=0.01, ha="left", y=0.995)
        fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.07, hspace=0.35)
        for e in ("png", "pdf"): fig.savefig(f"{FIG}/ablation_{m}_by_dataset{SFX}_light.{e}", dpi=160)
        plt.close(fig)
    pd.DataFrame(rows).to_csv(f"{A}/summary_by_dataset.tsv", sep="\t", index=False, float_format="%.4f")


def main():
    rng = np.random.default_rng(0)
    P, W, X = load(); S, ceil = summary(P, W, X, rng)
    global NPB, NPB_DE; NPB, NPB_DE = len(P), int(P.copy_de.notna().sum())
    fig_metrics(S, ceil, dataset_ceilings(P, W, X))
    if GUIDE: return
    T = fig_contrasts(P, W, rng); fig_by_dataset(P, W, X, rng)
    pd.set_option("display.width", 220)
    print(S[["metric", "variant", "ref", "mean", "lo", "hi"]].round(3).to_string(index=False)); print(ceil)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
