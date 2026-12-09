"""Fear, group 1: the three sections of the before/after page (mvi_page_template.html) as static figures, one panel per
cell type, drawn the way the page draws them. Coordinates are the page's own (mvi_export.py JSON, argv[1]):
  embedding  PCA of the 30-d MultiVI embedding; blue = input (24 h Trap-), red = group 1 (Fos-Trap+, 24 h)
  e          PCA of e (Bolero10M+AP1) at AP-1 = 0; same metacells as above
  dial       same e map; blue = input metacells at AP-1 = 0, red = the same metacells at the paper's high AP-1
Grey: input metacells of every cell type, one shade each (same in every panel). Axis limits per map as on the page (the
e and dial sections share theirs). Writes full/fear_page_<section>.png."""
import sys, json, colorsys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
FU = "__BENCH_ROOT__/stim_ap1/repro2/full"
FG, MUTED, LINE = "#17181c", "#5d6170", "#dcdee6"
BEFORE, G1 = "#0a5cff", "#f0003c"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "savefig.facecolor": "white", "figure.facecolor": "white"})
J = json.load(open(sys.argv[1]))
fmt = lambda v: ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):g}"
D = J["dial"]["Fear"]
SEC = {
    "embedding": dict(tab="Cell embedding (Poisson MultiVI)", x="PC1 of the Poisson MultiVI embedding", y="PC2",
                      before="24 h Trap− {c}", after="Fos-Trap+ {c} cells, 24 h group",
                      sub="Each point is a metacell's 30-d Poisson MultiVI embedding, the cell input of every Bolero model.",
                      method="PCA of the 30-d embedding, fit on the input, group 1 and group 2 metacells of all cell types."),
    "e": dict(tab="e of the embedding", x="PC1 of e", y="PC2 of e",
              before="24 h Trap− {c}, AP-1 = 0", after="Fos-Trap+ {c} cells, 24 h group, AP-1 = 0",
              sub="Each point is the condition vector e (768-d) that Bolero10M+AP1 makes from a metacell's embedding, with AP-1 held at 0. "
                  "Only the embedding differs between blue and red.",
              method="Plain PCA of the full 768-d e, fit on every point of both e sections; same map as the AP-1 dial figure."),
    "dial": dict(tab="e with the AP-1 dial", x="PC1 of e", y="PC2 of e",
                 before="24 h Trap− {c}, AP-1 = 0",
                 after=f"Same metacells, AP-1 = {fmt(D['hi'])} (the preprint's prediction of Fos-Trap+)",
                 sub="The preprint's route: the input embedding is kept and only AP-1 changes.",
                 method=f"Same map as the e figure. AP-1 only changes e's shared part (dims 513–768), by the same vector for every cell type "
                        f"(|Δe| = {D['shift']} from low to high). That direction is almost orthogonal to PC1 and PC2 (loading {D['a12'][0]} and "
                        f"{D['a12'][1]}); it is mostly PC{D['apc']} (loading {D['aload']}), so on this map the dial barely moves the points."),
}


def extent(secs):
    P = np.array([p for s in secs for c in J[s]["Fear"]["cells"] for g in ("input", "group1", "group2") for p in J[s]["Fear"]["pts"][c][g]])
    lo, hi = P.min(0), P.max(0); pad = 0.05 * (hi - lo); return lo - pad, hi + pad


for sec, S in SEC.items():
    d = J[sec]["Fear"]; cells, pts = d["cells"], {c: {g: np.array(v) for g, v in d["pts"][c].items()} for c in d["cells"]}
    lo, hi = extent(["embedding"] if sec == "embedding" else ["e", "dial"])
    n = len(cells)
    shade = {c: colorsys.hls_to_rgb(230 / 360, (64 + 26 * i / (n - 1)) / 100, 0.06) for i, c in enumerate(cells)}   # greys hsl(230 6% 64..90%), lighter than the page
    nc = 4; nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.9 * nc, 4.6 * nr + 2.4), squeeze=False)
    for ax, c in zip(axs.flat, cells):
        for o in cells:
            ax.scatter(*pts[o]["input"].T, s=9, color=shade[o], alpha=0.75, lw=0, zorder=1)
        ax.scatter(*pts[c]["input"].T, s=30, color=BEFORE, lw=0.9, ec="white", zorder=3)
        ax.scatter(*pts[c]["group1"].T, s=30, color=G1, lw=0.9, ec="white", zorder=4)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(LINE)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=4, color=LINE)
        ax.set_xlabel(f"{S['x']} ({round(d['ve'][0] * 100)}%)", color=MUTED, fontsize=9.5)
        ax.set_ylabel(f"{S['y']} ({round(d['ve'][1] * 100)}%)", color=MUTED, fontsize=9.5)
        ax.set_title(c, fontsize=12.5, fontweight="bold", loc="left", pad=6)
        ax.text(1, 1.02, f"before {len(pts[c]['input'])}   after {len(pts[c]['group1'])}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, color=MUTED)
    for ax in axs.flat[n:]:
        ax.axis("off")
    fig.subplots_adjust(left=0.05, right=0.985, top=1 - 1.75 / fig.get_figheight(), bottom=1.25 / fig.get_figheight(), wspace=0.26, hspace=0.42)
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    for ax in axs.flat[:n]:   # each panel on a card, as the page's plot box
        (x0, y0), (x1, y1) = inv.transform(ax.get_tightbbox(r).get_points()); px, py = 0.006, 0.006 * fig.get_figwidth() / fig.get_figheight()
        fig.patches.append(FancyBboxPatch((x0 - px, y0 - py), x1 - x0 + 2 * px, y1 - y0 + 2 * py, boxstyle="round,pad=0,rounding_size=0.004",
                                          transform=fig.transFigure, fc="none", ec=LINE, lw=1))
    H = fig.get_figheight()
    fig.text(0.012, 1 - 0.22 / H, f"Fear engram: {S['tab']}", fontsize=16, fontweight="bold", va="top")
    fig.text(0.012, 1 - 0.62 / H, S["sub"] + " Grey: input metacells of all cell types; one panel per cell type.", fontsize=10.5, color=MUTED, va="top")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=BEFORE, mec="white", ms=9, label=S["before"].format(c="[cell type]")),
                        Line2D([], [], marker="o", ls="", mfc=G1, mec="white", ms=9, label=S["after"].format(c="[cell type]"))],
               loc="upper left", bbox_to_anchor=(0.008, 1 - 0.92 / H), ncol=2, frameon=False, fontsize=10.5, handletextpad=0.3, columnspacing=2)
    fig.text(0.012, 0.22 / H, S["method"], fontsize=9.5, color=MUTED, va="bottom", wrap=True)
    out = f"{FU}/fear_page_{sec}.png"; fig.savefig(out, dpi=140); plt.close(fig); print("wrote", out, flush=True)
