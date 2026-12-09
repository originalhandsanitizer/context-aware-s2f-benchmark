"""RNA: Scooby vs Bolero retrained on NeurIPS BMMC (gene stage, fold 3 held out), Scooby's fold-3 test genes that are also
fold 3 in Bolero's gene-window table, 21 cell types, same truth (Scooby pseudobulk RNA, scooby_bench/score.py).
Bolero per cell type = mean over its clean pseudobulks. Metrics as score.py: each cell-type column scaled to 1e6 over the
scored genes, log2(x+1); (a) across-gene Pearson per cell type (mean of 21); (b) deviation r. Paired bootstrap (300) 95% CI
of the difference to published Scooby; Wilcoxon over the 21 per-cell-type r.
Every reference-signal input = the shared p0 track (Bolero's own BMMC training signal).
Outputs results/rna_compare{OUT}.tsv, figures/rna_white_a.{png,pdf,jpg}, figures/rna_white_b.{png,pdf,jpg}
"""
import os, glob, importlib.util, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap, to_rgb
from scipy.stats import wilcoxon
B = "__BENCH_ROOT__"; D = f"{B}/bmmc_fold3/gene"
spec = importlib.util.spec_from_file_location("sc", f"{B}/scooby_bench/score.py"); sc = importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
INK, GRID = "#222222", "#B8B8B8"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#555555", "font.size": 10,
                     "axes.titlesize": 10, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.transparent": False})
cmap_for = lambda c: LinearSegmentedColormap.from_list("m", [1 - (1 - np.array(to_rgb(c))) * 0.18, np.array(to_rgb(c)), np.array(to_rgb(c)) * 0.45])


def load_gene(pattern, CT, n):
    P = np.full((n, len(CT)), np.nan)
    for f in sorted(glob.glob(pattern)):
        q = np.load(f, allow_pickle=True)
        P[q["gene_idx"]] = np.stack([q["pred"][q["celltype"] == c].mean(0) for c in CT], 1)
    return P


def load_scooby_genes(pattern, CT, n):
    P = np.full((n, len(CT)), np.nan)
    for f in sorted(glob.glob(pattern)):
        q = np.load(f, allow_pickle=True); order = [list(q["celltypes"]).index(c) for c in CT]; P[q["idx"]] = q["pred"][:, order]
    return P


SR = f"{B}/scooby_ref/preds"


def bolero_truth(CT, G):
    """Ground truth in Bolero's definition: whole-gene 10x counts. Per cell type = mean CPM over its clean pseudobulks
    (make_gene_table.py: member metacells' gene counts summed, CPM, log1p; built like Bolero's released gene table)."""
    import joblib
    src = open(f"{B}/bmmc_fold3/infer_fold3.py").read(); i = src.index("SUB2CT = "); ns = {}
    exec(src[i:src.index("}", i) + 1], ns); SUB2CT = ns["SUB2CT"]
    F = pd.read_feather(f"{D}/NeurIPSBMMC.clean.cond_pseudobulk.log1pCPM.feather")
    sub = joblib.load(f"{B}/bmmc_fold3/records_clean.cov5000000.joblib")["pseudobulk_annot"].loc[F.index, "subclass"]
    ct = sub.map(SUB2CT); ok = ct.notna().values
    T2 = np.expm1(F[ok].astype(float)).groupby(ct[ok].values).mean()
    return T2.reindex(CT).T.reindex(G.gene_id).values


def main():
    import sys
    SUF = sys.argv[1] if len(sys.argv) > 1 else ""        # "" = 12-epoch gene runs, "-e20" = 20-epoch gene runs
    BT = len(sys.argv) > 2 and sys.argv[2] == "bolero_truth"   # score against Bolero's definition of the truth
    OUT = SUF + ("-bolero_truth" if BT else "")
    ep = {"": "12", "-e20": "20"}.get(SUF, SUF)
    CT, rna, atac = sc.load(); G, T = rna["feat"], rna["T"]; n = len(G)
    if BT:
        T = bolero_truth(CT, G)
    M = [("Scooby (published)", "#D9822B", rna["scooby"], True),
         ("Scooby init check (published weights via ScoobyRef)", "#999999", load_scooby_genes(f"{SR}/init_ref-s0-ref-genes_*.npz", CT, n), False),
         ("Scooby +7 epochs, no reference (control)", "#8C4A12", load_scooby_genes(f"{SR}/noref_long-s36484-none-genes_*.npz", CT, n), False),
         ("Scooby +7 epochs, + reference track", "#C2185B", load_scooby_genes(f"{SR}/ref_long-s36484-ref-genes_*.npz", CT, n), False),
         ("Bolero retrained, no reference signal\n(trained and run DNA-only)", "#15918A", load_gene(f"{D}/preds/nosignal{SUF}-none_*.npz", CT, n), True),
         ("Bolero retrained, with reference signal", "#3566B0", load_gene(f"{D}/preds/signal{SUF}-ref_*.npz", CT, n), True),
         ("Bolero retrained with reference, run without it", "#7FA0D8", load_gene(f"{D}/preds/signal{SUF}-none_*.npz", CT, n), False),
         ("Bolero-10M (published, with reference signal;\nfold 3 SEEN in its training)", "#7A4FB8", rna["Bolero"], True),
         ("Dataset-average expression\n(no model; same for every cell type)", "#6E6E6E", rna["reference"], "a")]
    m = (G.set == "S").values & (G.bolero_fold.astype(str) == "3").values & np.isfinite(T).all(1)
    keep = []
    for x in M:
        cov = np.isfinite(x[2][m]).all(1).mean()
        if cov >= 0.99: keep.append(x)
        else: print(f"skip (covers {cov:.1%} of test genes):", x[0].replace(chr(10), " "))
    M = keep
    for _, _, P, _ in M: m &= np.isfinite(P).all(1)
    idx = np.where(m)[0]; print("genes", len(idx), flush=True)
    rng = np.random.default_rng(0); boots = [rng.choice(idx, len(idx), replace=True) for _ in range(300)]
    base = sc.metrics(M[0][2][idx], T[idx]); bb = [sc.metrics(M[0][2][b], T[b]) for b in boots]
    rows, res = [], []
    for nm, c, P, fig in M:
        r = sc.metrics(P[idx], T[idx]); res.append((nm, c, r, fig)); row = dict(model=nm.replace("\n", " "), across_gene_mean_r=r["across_mean"], deviation_r=r["dev_r"])
        if nm != M[0][0]:
            bm = [sc.metrics(P[b], T[b]) for b in boots]
            da = np.array([x["across_mean"] - y["across_mean"] for x, y in zip(bm, bb)]); dd = np.array([x["dev_r"] - y["dev_r"] for x, y in zip(bm, bb)])
            d = r["per_ct"] - base["per_ct"]
            row.update(d_across=r["across_mean"] - base["across_mean"], d_across_CI=f"[{np.percentile(da, 2.5):+.4f}, {np.percentile(da, 97.5):+.4f}]",
                       d_dev=r["dev_r"] - base["dev_r"], d_dev_CI=f"[{np.percentile(dd, 2.5):+.4f}, {np.percentile(dd, 97.5):+.4f}]",
                       celltypes_better=f"{int((d > 0).sum())}/{len(d)}", wilcoxon_p=wilcoxon(d).pvalue if np.any(d != 0) else np.nan)
        rows.append(row)
    tab = pd.DataFrame(rows); tab.to_csv(f"{D}/results/rna_compare{OUT}.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70): print(tab.round(4).to_string(index=False))
    A = [x for x in res if x[3]]; Bd = [x for x in res if x[3] is True]
    hi = max(max(r["lp"].max(), r["lt"].max()) for _, _, r, _ in A) * 1.02
    fig, axs = plt.subplots(1, len(A), figsize=(5.2 * len(A), 5.4)); axs = np.atleast_1d(axs)
    for ax, (nm, c, r, _) in zip(axs, A):
        hb = ax.hexbin(r["lp"].ravel(), r["lt"].ravel(), gridsize=60, mincnt=1, cmap=cmap_for(c), norm=LogNorm(), linewidths=0, rasterized=True, extent=(0, hi, 0, hi))
        ax.plot([0, hi], [0, hi], color="#888888", lw=0.7, ls="--"); ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.set_title(nm); ax.set_xlabel("Predicted, log2(CPM+1)"); ax.set_ylabel("Observed, log2(CPM+1)")
        ax.text(0.03, 0.97, f"mean per-cell-type R = {r['across_mean']:.3f}\n{len(idx):,} genes x {len(CT)} cell types", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"))
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("points per hexagon (log scale)")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.suptitle("(a) Across-gene comparison, RNA, NeurIPS BMMC, held-out fold-3 genes" + ("; ground truth = whole-gene 10x counts (Bolero's definition)" if BT else ""), y=1.02)
    fig.tight_layout(); [fig.savefig(f"{D}/figures/rna_white_a{OUT}.{e}", dpi=170, bbox_inches="tight") for e in ("png", "pdf", "jpg")]; plt.close(fig)
    q = max(max(np.abs(r["dp"]).max(), np.abs(r["dt"]).max()) for _, _, r, _ in Bd) * 1.03
    fig, axs = plt.subplots(1, len(Bd), figsize=(5.2 * len(Bd), 5.4)); axs = np.atleast_1d(axs)
    for ax, (nm, c, r, _) in zip(axs, Bd):
        hb = ax.hexbin(r["dp"].ravel(), r["dt"].ravel(), gridsize=60, mincnt=1, cmap=cmap_for(c), norm=LogNorm(), linewidths=0, rasterized=True, extent=(-q, q, -q, q))
        ax.plot([-q, q], [-q, q], color="#888888", lw=0.7, ls="--")
        for v in (-1, 1): ax.axvline(v, color=GRID, lw=0.6); ax.axhline(v, color=GRID, lw=0.6)
        ax.set_xlim(-q, q); ax.set_ylim(-q, q); ax.set_aspect("equal"); ax.set_title(nm); ax.set_xlabel("Predicted deviation"); ax.set_ylabel("Observed deviation")
        ax.text(0.03, 0.97, f"Pearson R = {r['dev_r']:.3f}\nn = {r['dp'].size:,}", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"))
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("points per hexagon (log scale)")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.suptitle("(b) Between-cell-type deviations (minus cell-type mean, minus gene mean), RNA, same genes" + ("; ground truth = whole-gene 10x counts (Bolero's definition)" if BT else ""), y=1.02)
    fig.tight_layout(); [fig.savefig(f"{D}/figures/rna_white_b{OUT}.{e}", dpi=170, bbox_inches="tight") for e in ("png", "pdf", "jpg")]; plt.close(fig)
    # summary bars: same genes, 95% paired bootstrap CI of the difference to published Scooby added back
    import re
    order = [r for r in rows if not r["model"].startswith("Scooby init check") and not r["model"].startswith("Scooby +7 epochs, + reference") and not r["model"].startswith("Bolero retrained with reference, run without")]
    colors = {nm.replace("\n", " "): c for nm, c, _, _ in M}
    fig, axs = plt.subplots(1, 2, figsize=(max(10, 1.9 * len(order) * 2), 5.2))
    for ax, key, ck, lab in ((axs[0], "across_gene_mean_r", "d_across_CI", "Across-gene Pearson r (mean of 21 cell types)"),
                             (axs[1], "deviation_r", "d_dev_CI", "Between-cell-type deviation r")):
        base = order[0][key]
        for i, r in enumerate(order):
            v = r[key]; ax.bar(i, v, color=colors.get(r["model"], "#999999"), width=0.7)
            if isinstance(r.get(ck), str):
                lo, hi_ = map(float, re.findall(r"[-+]\d\.\d+", r[ck])); ax.errorbar(i, v, yerr=[[v - (base + lo)], [(base + hi_) - v]], color=INK, capsize=3, lw=1)
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.axhline(base, color="#D9822B", lw=1, ls="--"); ax.set_ylabel(lab)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([re.sub(r"(.{1,22})(\s|$)", r"\1\n", r["model"]).strip() for r in order], fontsize=7.5)
        ax.set_ylim(0.5 if key.startswith("across") else 0, 1.0)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.suptitle(f"RNA, NeurIPS BMMC, held-out fold-3 genes ({len(idx):,}), 21 cell types" + ("; ground truth = whole-gene 10x counts (Bolero's definition)" if BT else "") + ". Reference input = the same track for every model "
                 "(Bolero's own BMMC ATAC training signal). Error bars: 95% paired bootstrap CI.", fontsize=9.5, y=1.03)
    fig.tight_layout(); [fig.savefig(f"{D}/figures/rna_summary_bar{OUT}.{e}", dpi=170, bbox_inches="tight") for e in ("png", "pdf", "jpg")]; plt.close(fig)
    print("saved")


if __name__ == "__main__":
    main()
