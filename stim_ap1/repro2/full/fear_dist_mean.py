"""Fear, group 1: mean-only summary of the distance matrices (fear_page_dist.py), drawn as dist_summary_mean.png.
Per space, two bars in SD units (distance / overall SD of the 24 h Trap- metacells in that space):
  between  mean distance from a cell type's Trap- centroid to every other cell type's (off-diagonal row mean), averaged over cell types
  shift    distance between a cell type's before and after centroids, averaged over cell types
Spaces: MultiVI embedding (Trap- -> Fos-Trap+), e at AP-1 = 0 (same metacells). Writes full/fear_dist_mean.png."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FU = "__BENCH_ROOT__/stim_ap1/repro2/full"
ORDER = ["CA1", "CA3", "DG", "SUBGlut", "ENTGlut", "PPPGlut", "CGEGaba", "MGEGaba", "Astrocytes", "Microglia", "Oligodendrocytes", "OtherNonN"]
C = 512
TXT, MUTE, GRID = "#1a1a19", "#5d6170", "#e3e5ec"
C_BET, C_SH = "#3b4cc0", "#d6604d"
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT, "font.size": 11,
                     "savefig.facecolor": "white", "font.family": "DejaVu Sans"})
G = json.load(open(f"{FU}/Fear/spec_groups.json")); ks = [k for k in ORDER if k in G] + sorted(k for k in G if k not in ORDER)
z = np.load(f"{FU}/e_Fear.npz", allow_pickle=True); sm = z["shared_mid"].astype(float); hi = float(z["hi"])
at0 = lambda Y: np.c_[Y[:, :C], np.repeat(sm[None], len(Y), 0)]
pts = {"embedding": ({k: z[f"input|{k}|emb"].astype(float) for k in ks}, {k: z[f"group1|{k}|emb"].astype(float) for k in ks}),
       "e": ({k: at0(z[f"input|{k}|meta_lo"].astype(float)) for k in ks}, {k: at0(z[f"group1|{k}|meta_lo"].astype(float)) for k in ks})}
X = {s: np.vstack(list(pts[s][0].values())) for s in ("embedding", "e")}
sd = {s: float(np.sqrt(((v - v.mean(0)) ** 2).sum(1).mean())) for s, v in X.items()}
n = len(ks); M = {}
for s, (b, a) in pts.items():
    cb = np.array([b[k].mean(0) for k in ks]); ca = np.array([a[k].mean(0) for k in ks])
    Db = np.linalg.norm(cb[:, None] - cb[None], axis=-1) / sd[s]
    bet = np.array([Db[i][np.arange(n) != i].mean() for i in range(n)]); sh = np.linalg.norm(ca - cb, axis=1) / sd[s]
    M[s] = (bet.mean(), sh.mean())
    print(s, "between %.3f shift %.3f ratio %.3f" % (*M[s], M[s][1] / M[s][0]), flush=True)

LAB = {"embedding": ("Cell embedding\n(Poisson MultiVI, 30-d)", "#0a5cff"), "e": ("Condition vector e\n(Bolero10M+AP1, AP-1 = 0)", "#f0003c")}
fig, ax = plt.subplots(figsize=(7.2, 6))
xs = np.array([0, 1.2]); w = 0.38
ax.bar(xs - w / 2, [M[s][0] for s in M], w, color=C_BET, label="distance to other cell types (24 h Trap−)", zorder=2)
ax.bar(xs + w / 2, [M[s][1] for s in M], w, color=C_SH, label="shift of the same cell type (before → after)", zorder=2)
for x, s in zip(xs, M):
    ax.text(x - w / 2, M[s][0] + 0.02, f"{M[s][0]:.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.text(x + w / 2, M[s][1] + 0.02, f"{M[s][1]:.2f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.text(x, -0.2, f"shift / distance = {M[s][1] / M[s][0]:.2f}", ha="center", va="top", fontsize=11, color=MUTE)
ax.set_xticks(xs); ax.set_xticklabels([LAB[s][0] for s in M], fontsize=12)
for t, s in zip(ax.get_xticklabels(), M): t.set_color(LAB[s][1]); t.set_fontweight("bold")
ax.set_ylim(0, 1.3); ax.set_ylabel("distance (SD units)")
ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#b9bdc9")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=1, frameon=False, fontsize=11)
ax.set_title("Fear engram: mean over cell types", fontsize=15, fontweight="bold", loc="left", pad=62)
fig.text(0.02, -0.075, f"Centroid distances ÷ overall SD of the 24 h Trap− metacells (Poisson MultiVI {sd['embedding']:.2f}, e {sd['e']:.2f}); "
         f"\naveraged over the {n} cell types. Before = 24 h Trap− (model input); after = Fos-Trap+.", fontsize=9.5, color=MUTE, va="top")
out = f"{FU}/fear_dist_mean.png"; fig.savefig(out, dpi=150, bbox_inches="tight"); print("wrote", out)
