"""Combined figures of the blog (2026-12-08), in the style and colours of scatter_blog.py / main_figure.py.
Reads the cached scores of compare_folds.py (fold4/cache/scores_{atac,rna}.pkl); nothing is scored again.
usage: $SPY fold4/blog_figures.py -> fold4/figures/blog_fig{1,2,4}.{png,pdf}
  fig1  a: deviation r bars (ATAC, RNA); b, c: deviation scatters of the five models (ATAC, RNA)
  fig2  across-peak (a) and across-gene (b) scatters, five models and the dataset average
  fig4  Scooby and four Bolero settings: ATAC across-peak, ATAC deviation, RNA across-gene, RNA deviation
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap, to_rgb
F = "__BENCH_ROOT__/fold4"
INK, GRID = "#222222", "#B8B8B8"
cmap_for = lambda c: LinearSegmentedColormap.from_list("m", [1 - (1 - np.array(to_rgb(c))) * 0.18, np.array(to_rgb(c)), np.array(to_rgb(c)) * 0.45])
MAIN = [("scooby", "Scooby", "#D9822B"), ("dna_only", "Bolero, DNA-only mode", "#7FA0D8"), ("signal_aware", "Bolero, signal-aware mode\n(given the reference signal)", "#3566B0"),
        ("ref-FOLD_1", "AlphaGenome 2, cell-type lookup", "#B23A48"), ("cells-FOLD_1", "AlphaGenome 2, cell expression", "#D9668A")]
AVG = ("average", "Dataset average (no model)", "#6E6E6E")
ABL = [("scooby", "Scooby", "#D9822B"), ("ablation", "Bolero, trained and run\nwithout the reference signal", "#15918A"), ("dna_only", "Bolero, DNA-only mode", "#7FA0D8"),
       ("signal_aware", "Bolero, signal-aware mode\n(given the reference signal)", "#3566B0"), ("b10m", "Bolero-10M (published,\nsaw both folds in training)", "#7A4FB8")]
Z = {m: pd.read_pickle(f"{F}/cache/scores_{m}.pkl") for m in ("atac", "rna")}
UNIT = {"atac": "peaks", "rna": "genes"}; NAME = {"atac": "ATAC", "rna": "RNA"}
LAB = 19   # row label size


def scatter_row(sf, m, kind, use, ncol=None):
    """one row of hexbin panels in the subfigure sf; kind "a" = across-feature, "b" = deviations"""
    r3, r4 = Z[m]["r3"], Z[m]["r4"]; cat = lambda k, v: np.concatenate([r3[k][v].ravel(), r4[k][v].ravel()])
    kx, ky, sk = ("lp", "lt", "across") if kind == "a" else ("dp", "dt", "dev")
    hi = max(max(np.abs(cat(k, kx)).max(), np.abs(cat(k, ky)).max()) for k, *_ in use) * 1.02; lo = 0 if kind == "a" else -hi
    axs = sf.subplots(1, ncol or len(use))
    for ax in axs[len(use):]: ax.axis("off")
    for ax, (k, lab, hue) in zip(axs, use):
        hb = ax.hexbin(cat(k, kx), cat(k, ky), gridsize=70, mincnt=1, cmap=cmap_for(hue), norm=LogNorm(), linewidths=0, rasterized=True, extent=(lo, hi, lo, hi))
        ax.plot([lo, hi], [lo, hi], color="#888888", lw=0.7, ls="--"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(lab, fontsize=14); a, b = r3[k][sk], r4[k][sk]
        if kind == "a": ax.set_xlabel("Predicted, log2(CPM+1)", fontsize=12); ax.set_ylabel("Observed, log2(CPM+1)", fontsize=12)
        else:
            for v in (-1, 1): ax.axvline(v, color=GRID, lw=0.6); ax.axhline(v, color=GRID, lw=0.6)
            ax.set_xlabel("Predicted deviation", fontsize=12); ax.set_ylabel("Observed deviation", fontsize=12)
        ax.text(0.03, 0.97, f"r = {(a + b) / 2:.2f}\nfold 3: {a:.2f}\nfold 4: {b:.2f}", transform=ax.transAxes, va="top", fontsize=12,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"))
        cb = sf.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("points per hexagon (log scale)")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)


def bars(sf):
    """deviation r of the five models, ATAC and RNA (as main_figure.py)"""
    axs = sf.subplots(1, 4, sharey=False, gridspec_kw=dict(width_ratios=[0.55, 1, 1, 0.35]))
    axs[0].axis("off"); axs[3].axis("off")
    for ax, m, ttl in zip(axs[1:3], ("atac", "rna"), ("Chromatin accessibility (ATAC)", "Gene expression (RNA)")):
        z = Z[m]; r3, r4 = z["r3"], z["r4"]
        grp = [0 if k == "scooby" else 2 if "FOLD" in k else 1 for k, _, _ in MAIN]  # Scooby, Bolero, AlphaGenome 2
        ys = [len(MAIN) - 1 - i + 0.55 * (2 - g) for i, g in enumerate(grp)]
        for i, (k, lab, col) in enumerate(MAIN):
            a, b = r3[k]["dev"], r4[k]["dev"]; mean = (a + b) / 2; lo, hi = np.percentile((r3[k]["bd"] + r4[k]["bd"]) / 2, [2.5, 97.5]); y = ys[i]
            ax.barh(y, mean, height=0.62, color=col, zorder=2, linewidth=0)
            ax.scatter([a, b], [y + 0.16, y - 0.16], s=42, facecolor="white", edgecolor=INK, lw=1.1, zorder=4)
            ax.text(max(a, b) + 0.02, y, f"{mean:.2f}", va="center", ha="left", fontsize=15, color=INK)
        ax.set_title(f"{ttl}\n{z['n3'][0]:,} + {z['n4'][0]:,} held-out {UNIT[m]}", fontsize=15)
        ax.set_xlim(0, 0.95); ax.set_xlabel("Deviation r", fontsize=14); ax.tick_params(axis="x", labelsize=13); ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0); ax.set_yticks(ys)
        ax.set_yticklabels([lab for _, lab, _ in MAIN] if m == "atac" else [], fontsize=15)


def save(fig, name):
    for e in ("png", "pdf"): fig.savefig(f"{F}/figures/{name}.{e}", dpi=250, facecolor="white")
    plt.close(fig); print("wrote", name, flush=True)


def label(sf, s): sf.suptitle(s, x=0.005, ha="left", fontsize=LAB, fontweight="bold")


def fig1():
    fig = plt.figure(figsize=(26, 16.6), layout="constrained"); fig.patch.set_facecolor("white")
    sfs = fig.subfigures(3, 1, height_ratios=[4.6, 6, 6], hspace=0.03)
    bars(sfs[0]); label(sfs[0], "a  Deviation r, mean of folds 3 and 4")
    scatter_row(sfs[1], "atac", "b", MAIN); label(sfs[1], "b  ATAC, predicted against observed deviations")
    scatter_row(sfs[2], "rna", "b", MAIN); label(sfs[2], "c  RNA, predicted against observed deviations")
    save(fig, "blog_fig1")


def fig2():
    fig = plt.figure(figsize=(31, 12), layout="constrained"); fig.patch.set_facecolor("white")
    sfs = fig.subfigures(2, 1, hspace=0.03)
    scatter_row(sfs[0], "atac", "a", MAIN + [AVG]); label(sfs[0], "a  ATAC, across peaks")
    scatter_row(sfs[1], "rna", "a", MAIN + [AVG]); label(sfs[1], "b  RNA, across genes")
    save(fig, "blog_fig2")


def fig4():
    fig = plt.figure(figsize=(31, 24), layout="constrained"); fig.patch.set_facecolor("white")
    sfs = fig.subfigures(4, 1, hspace=0.03)
    for sf, (m, kind, s) in zip(sfs, (("atac", "a", "a  ATAC, across peaks"), ("atac", "b", "b  ATAC, deviations (minus peak mean and cell-type mean)"),
                                      ("rna", "a", "c  RNA, across genes"), ("rna", "b", "d  RNA, deviations (minus gene mean and cell-type mean)"))):
        scatter_row(sf, m, kind, ABL + ([AVG] if kind == "a" else []), ncol=6); label(sf, s)
    save(fig, "blog_fig4")


if __name__ == "__main__":
    fig1(); fig2(); fig4()
