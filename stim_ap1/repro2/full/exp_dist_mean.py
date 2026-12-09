"""Experimental setting (exp_dist_export.py JSON, argv[1]): mean-only summary of the distance matrices for KA, Fear and
MultipleSclerosis, one figure per dataset, drawn as fear_dist_mean.png. Per space, two bars in SD units (distance /
overall SD of the dataset's control metacells, all control groups pooled):
  between  mean distance from a cell type's control centroid to every other cell type's (off-diagonal row mean of
           control vs control)
  shift    distance between a cell type's control and stimulated centroids (diagonal of stimulated vs control)
Per cell type averaged over the dataset's comparisons that have it (Fear: 10d, 24hr, 48hr Trap vs Neg; MS: Early and
Late vs Ctrl, Peak has no shared cell type), then over cell types. Spaces: MultiVI embedding, e (Bolero10M+AP1, AP-1 = 0).
Writes full/exp_dist_mean_<dataset>.png."""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FU = "__BENCH_ROOT__/stim_ap1/repro2/full"
TXT, MUTE, GRID = "#1a1a19", "#5d6170", "#e3e5ec"
C_BET, C_SH = "#3b4cc0", "#d6604d"
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT, "font.size": 11,
                     "savefig.facecolor": "white", "font.family": "DejaVu Sans"})
J = json.load(open(sys.argv[1]))["ds"]
NAME = {"KA": ("KA", "PBS", "KA2h"), "Fear": ("Fear engram", "Neg", "Trap"), "MultipleSclerosis": ("Multiple sclerosis", "Ctrl", "MS")}
LAB = {"embedding": ("Cell embedding\n(Poisson MultiVI, 30-d)", "#0a5cff"), "e": ("Condition vector e\n(Bolero10M+AP1, AP-1 = 0)", "#f0003c")}

R = {}
for d, (title, cl, sl) in NAME.items():
    v = J[d]; gs = [g for g in v["groups"] if g["cells"]]
    M = {}
    for s in LAB:
        bet, sh = {}, {}
        for g in gs:
            Dc = np.array(g[s][0]) / v["sd"][s]; Ds = np.array(g[s][1]) / v["sd"][s]; n = len(g["cells"])
            for i, k in enumerate(g["cells"]):
                bet.setdefault(k, []).append(Dc[i][np.arange(n) != i].mean()); sh.setdefault(k, []).append(Ds[i, i])
        ks = list(bet)
        M[s] = (np.mean([np.mean(bet[k]) for k in ks]), np.mean([np.mean(sh[k]) for k in ks]))
        print(d, s, "between %.3f shift %.3f ratio %.3f | %d cell types" % (*M[s], M[s][1] / M[s][0], len(ks)), flush=True)
    R[d] = (M, len(ks), gs, v)
    top = max(1.3, 1.15 * max(max(m) for m in M.values()))
    fig, ax = plt.subplots(figsize=(7.2, 6))
    xs = np.array([0, 1.2]); w = 0.38
    ax.bar(xs - w / 2, [M[s][0] for s in M], w, color=C_BET, label=f"distance to other cell types (control)", zorder=2)
    ax.bar(xs + w / 2, [M[s][1] for s in M], w, color=C_SH, label="shift of the same cell type (control → stimulated)", zorder=2)
    for x, s in zip(xs, M):
        ax.text(x - w / 2, M[s][0] + 0.02 * top / 1.3, f"{M[s][0]:.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.text(x + w / 2, M[s][1] + 0.02 * top / 1.3, f"{M[s][1]:.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.text(x, -0.2 * top / 1.3, f"shift / distance = {M[s][1] / M[s][0]:.2f}", ha="center", va="top", fontsize=11, color=MUTE)
    ax.set_xticks(xs); ax.set_xticklabels([LAB[s][0] for s in M], fontsize=12)
    for t, s in zip(ax.get_xticklabels(), M): t.set_color(LAB[s][1]); t.set_fontweight("bold")
    ax.set_ylim(0, top); ax.set_ylabel("distance (SD units)")
    ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#b9bdc9")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=1, frameon=False, fontsize=11)
    ax.set_title(f"{title}: mean over cell types", fontsize=15, fontweight="bold", loc="left", pad=62)
    comp = "; ".join(f"{g['g']} vs {g['ctrl']}" for g in gs)
    fig.text(0.02, -0.075, f"Centroid distances ÷ overall SD of the dataset's control metacells (Poisson MultiVI {v['sd']['embedding']:.2f}, "
             f"e {v['sd']['e']:.2f});\naveraged over the comparisons ({comp}), then over the {len(ks)} cell types.",
             fontsize=9.5, color=MUTE, va="top")
    out = f"{FU}/exp_dist_mean_{d}.png"; fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig); print("wrote", out, flush=True)

# all three datasets in one figure: one panel per dataset, shared y axis (full/exp_dist_mean_3ds.png)
top = 1.15 * max(max(m) for M, *_ in R.values() for m in M.values())
SUB = {"KA": "KA2h vs PBS", "Fear": "Trap vs Neg at 10d, 24hr, 48hr", "MultipleSclerosis": "Early and Late vs Ctrl"}
fig, axs = plt.subplots(1, 3, figsize=(17, 6.4), sharey=True, gridspec_kw=dict(wspace=0.08))
xs = np.array([0, 1.2]); w = 0.38
for ax, (d, (M, nk, gs, v)) in zip(axs, R.items()):
    ax.bar(xs - w / 2, [M[s][0] for s in M], w, color=C_BET, label="distance to other cell types (control)", zorder=2)
    ax.bar(xs + w / 2, [M[s][1] for s in M], w, color=C_SH, label="shift of the same cell type (control → stimulated)", zorder=2)
    for x, s in zip(xs, M):
        ax.text(x - w / 2, M[s][0] + 0.02, f"{M[s][0]:.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.text(x + w / 2, M[s][1] + 0.02, f"{M[s][1]:.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.text(x, -0.27, f"shift / distance = {M[s][1] / M[s][0]:.2f}", ha="center", va="top", fontsize=10.5, color=MUTE)
    ax.set_xticks(xs); ax.set_xticklabels(["Cell embedding\n(Poisson MultiVI, 30-d)", "Condition vector e\n(AP-1 = 0)"], fontsize=11.5)
    for t, s in zip(ax.get_xticklabels(), M): t.set_color(LAB[s][1]); t.set_fontweight("bold")
    ax.set_xlim(-0.6, 1.8); ax.set_ylim(0, top)
    ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#b9bdc9")
    ax.set_title(NAME[d][0], fontsize=14.5, fontweight="bold", loc="left", pad=26)
    ax.text(0, 1.015, SUB[d] + f"; {nk} cell types", transform=ax.transAxes, fontsize=10, color=MUTE, va="bottom", ha="left")
axs[0].set_ylabel("distance (SD units)")
fig.suptitle("Mean over cell types, experimental setting", fontsize=16, fontweight="bold", x=0.06, ha="left", y=1.06)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.055, 1.01), ncol=2, frameon=False, fontsize=11)
fig.subplots_adjust(top=0.84)
fig.text(0.06, -0.1, "Centroid distances ÷ overall SD of the dataset's control metacells (all control groups pooled); per cell type "
         "averaged over the dataset's comparisons, then over cell types. MS Peak has no cell type with metacells on both sides.\n"
         "e = condition vector of Bolero10M+AP1 at AP-1 = 0.",
         fontsize=9.5, color=MUTE, va="top")
out = f"{FU}/exp_dist_mean_3ds.png"; fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig); print("wrote", out, flush=True)
