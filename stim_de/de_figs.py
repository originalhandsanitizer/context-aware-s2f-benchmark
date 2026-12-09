"""Panels a and b of the stimulation benchmark restricted to differential features: for each held-out stimulated
pseudobulk, only the DEGs / differentially accessible peaks of its unit (DESeq2 on metacells, stimulated vs matched
control, BH padj < 0.05 and |log2FC| > 1; de.py). Training-fold genes / peaks; everything else as in the full-feature
figures (a: y = observed stimulated, x = Bolero prediction or observed control; b: x = predicted LFC, y = observed
LFC, equal axes, least-squares line)."""
import os, sys, importlib.util, numpy as np, pandas as pd, matplotlib
from scipy.stats import binomtest
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap

B = "__BENCH_ROOT__"
OUT = f"{B}/stim_de"
DS = ["KA", "EE", "Fear", "Stress", "MultipleSclerosis"]
LAB = {"KA": "KA", "EE": "EE", "Fear": "Fear", "Stress": "Stress", "MultipleSclerosis": "MS"}
COLD = {"KA": "#E8878C", "EE": "#3FC8B2", "Fear": "#E0A44C", "Stress": "#5E87C9", "MultipleSclerosis": "#A58BD6"}
TXT, GRID = "#D4D4D4", "#77828F"
if os.environ.get("THEME") == "light":                     # opaque white background, Okabe-Ito dataset colours
    COLD = {"KA": "#D55E00", "EE": "#009E73", "Fear": "#E69F00", "Stress": "#0072B2", "MultipleSclerosis": "#CC79A7"}
    TXT, GRID = "#1a1a19", "#8a8985"


def apply_theme():
    """(re)apply this module's theme; call right before plotting, since imported modules may reset rcParams"""
    plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT,
                         "axes.edgecolor": GRID, "font.size": 10, "savefig.transparent": os.environ.get("THEME") != "light",
                         "savefig.facecolor": "white" if os.environ.get("THEME") == "light" else "none"})


apply_theme()


def hexcmap(d):
    """hexbin colour map for dataset d: dark -> colour -> light on the dark theme, light -> colour -> dark on white"""
    if os.environ.get("THEME") == "light":
        return LinearSegmentedColormap.from_list("m", ["#f1f0ec", COLD[d], "#1a1a19"])
    return LinearSegmentedColormap.from_list("m", ["#29313A", COLD[d], "#F5F5F5"])


def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.split("/")[-2], path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def de_sets(mod):
    sets = {}
    for d in DS:
        r = pd.read_csv(f"{OUT}/de_{mod}_{d}{"_test" if os.environ.get("STIM_FOLD") == "test" else ""}.tsv.gz", sep="\t", dtype={"feature": str})
        r = r[(r.padj < 0.05) & (r.log2FoldChange.abs() > 1)]
        for (k, g), x in r.groupby(["cls", "group"]):
            sets[(d, k, g)] = set(x.feature)
    return sets


def main(mod):
    sdir = "stim_rna" if mod == "RNA" else "stim_atac"
    feat = "gene" if mod == "RNA" else "peak"; what = "expression" if mod == "RNA" else "accessibility"
    sc = load_module(f"{B}/{sdir}/score.py")
    t, store = sc.score_set("train")
    sets = de_sets(mod)
    rows, keep = [], {}
    for _, r in t.iterrows():
        v = store[(r.dataset, r.pseudobulk)]; de = sets.get((r.dataset, r.cls, r.group), set())
        m = np.isin(np.asarray(v["genes"]).astype(str), list(de))
        if m.sum() < 5:
            continue
        keep[(r.dataset, r.pseudobulk)] = m
        rows.append(dict(dataset=r.dataset, pseudobulk=r.pseudobulk, unit=r.unit, n_de=int(m.sum()),
                         r_a1=corr(v["a1"][m], v["y"][m]), r_a2=corr(v["a2"][m], v["y"][m]), r_a3=corr(v["a3"][m], v["y"][m]),
                         r_lfc=corr(v["prd"][m], v["obs"][m])))
    s = pd.DataFrame(rows); s.to_csv(f"{OUT}/de_scores_{mod}.tsv", sep="\t", index=False, float_format="%.4f")
    st = []
    for d in DS + ["all"]:
        x = s if d == "all" else s[s.dataset == d]
        if not len(x): continue
        k1 = int((x.r_a1 > x.r_a3).sum()); k2 = int((x.r_a1 > x.r_a2).sum())
        st.append(dict(dataset=d, pseudobulks=len(x), units=x.unit.nunique(), median_n_de=x.n_de.median(),
                       a1_gt_a3=k1 / len(x), p_a1_a3=binomtest(k1, len(x)).pvalue, a1_gt_a2=k2 / len(x), p_a1_a2=binomtest(k2, len(x)).pvalue,
                       r_a1=x.r_a1.median(), r_a3=x.r_a3.median(), r_lfc=x.r_lfc.median()))
    st = pd.DataFrame(st); st.to_csv(f"{OUT}/de_stats_{mod}.tsv", sep="\t", index=False, float_format="%.4g")
    pd.set_option("display.width", 250); print(mod); print(st.round(3).to_string(index=False))

    # ---- panel a (gene/peak-level example): one representative pseudobulk per dataset (median a1 - a3 gap)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True); hi = 0
    for d in DS:
        x = s[s.dataset == d].assign(gap=lambda z: z.r_a1 - z.r_a3).sort_values("gap")
        if not len(x): continue
        r = x.iloc[len(x) // 2]; v = store[(d, r.pseudobulk)]; m = keep[(d, r.pseudobulk)]
        cls, grp = r.unit.split("|")[1:]
        for ax, k in zip(axs, ("a1", "a3")):
            ax.scatter(v[k][m], v["y"][m], s=9, color=COLD[d], alpha=0.6, lw=0,
                       label=f"{LAB[d]} | {cls} | {grp} (n={int(m.sum())}): r = {corr(v[k][m], v['y'][m]):.3f}")
            hi = max(hi, v[k][m].max(), v["y"][m].max())
    for ax, title, xl in zip(axs, ["a1 · x = Bolero prediction for the stimulated pseudobulk", "a2 · x = observed matched control (copy, no model)"],
                             ["Bolero prediction, stimulated (log1p CPM)", "Observed control (log1p CPM)"]):
        ax.plot([0, hi * 1.03], [0, hi * 1.03], color=GRID, ls="--", lw=0.8)
        ax.set_xlim(0, hi * 1.03); ax.set_ylim(0, hi * 1.03); ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=10); ax.set_xlabel(xl); ax.legend(fontsize=7.5, frameon=False, loc="upper left", markerscale=2.5)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Observed, stimulated (log1p CPM)")
    fig.suptitle(f"a (example)  y = observed stimulated {what}, one point per {feat}; DE {feat}s of the unit only (DESeq2 padj<0.05, |log2FC|>1)\n"
                 f"one representative held-out pseudobulk per dataset; training-fold {feat}s", fontsize=10)
    fig.tight_layout(); [fig.savefig(f"{OUT}/figures/panel_a_{mod}_DE.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)

    # ---- panel b (all pseudobulks pooled), equal axes, least-squares line
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    data = {d: (np.concatenate([store[(d, p)]["prd"][keep[(d, p)]] for p in s[s.dataset == d].pseudobulk]),
                np.concatenate([store[(d, p)]["obs"][keep[(d, p)]] for p in s[s.dataset == d].pseudobulk])) for d in DS if (s.dataset == d).any()}
    lim = max(np.abs(np.r_[x, y]).max() for x, y in data.values()) * 1.03
    tk = np.arange(-np.floor(lim / 2) * 2, lim + 1e-9, 2)
    fig, axs = plt.subplots(1, len(data), figsize=(5.6 * len(data), 5.4))
    for j, (d, (prd, obs)) in enumerate(data.items()):
        ax = axs[j]; ax.set_aspect("equal", adjustable="box"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        div = make_axes_locatable(ax)
        axt = div.append_axes("top", size="16%", pad=0.05, sharex=ax); axr = div.append_axes("right", size="16%", pad=0.05, sharey=ax)
        cax = div.append_axes("right", size="5%", pad=0.25)
        cmap = LinearSegmentedColormap.from_list("m", ["#29313A", COLD[d], "#F5F5F5"])
        hb = ax.hexbin(prd, obs, gridsize=50, extent=(-lim, lim, -lim, lim), mincnt=1, cmap=cmap, norm=LogNorm(), linewidths=0, rasterized=True)
        bins = np.linspace(-lim, lim, 61)
        axt.hist(prd, bins=bins, color="#9B9A97"); axr.hist(obs, bins=bins, color="#9B9A97", orientation="horizontal")
        for a_ in (axt, axr):
            for sp in ("top", "right", "left", "bottom"): a_.spines[sp].set_visible(False)
            a_.tick_params(axis="both", which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
        slope, icpt = np.polyfit(prd, obs, 1)
        ax.plot(np.array([-lim, lim]), icpt + slope * np.array([-lim, lim]), color=TXT, lw=1.2)
        ax.axhline(0, color=GRID, lw=0.5, ls=":"); ax.axvline(0, color=GRID, lw=0.5, ls=":")
        ax.set_xticks(tk); ax.set_yticks(tk)
        ax.text(0.97, 0.03, f"r = {corr(prd, obs):.2f}\nslope = {slope:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=10)
        cb = fig.colorbar(hb, cax=cax); cb.set_label(f"({feat}, pseudobulk) pairs per hexagon", fontsize=7.5); cb.outline.set_edgecolor(GRID)
        axt.set_title(f"{LAB[d]}  ({(s.dataset == d).sum()} pseudobulks)", fontsize=10)
        ax.set_xlabel("Predicted LFC (log2)")
        if j == 0: ax.set_ylabel("Observed LFC (log2)")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.suptitle(f"b  {mod}: DE {feat}s of each unit only (DESeq2 on metacells, padj<0.05, |log2FC|>1); each point = one {feat} in one held-out pseudobulk;\n"
                 "line = least-squares fit (observed ~ predicted); same scale and range on both axes | training-fold features", y=1.04, fontsize=10)
    [fig.savefig(f"{OUT}/figures/panel_b_{mod}_DE.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]


if __name__ == "__main__":
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    for mod in sys.argv[1:] or ["RNA", "ATAC"]:
        main(mod)
