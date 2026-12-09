"""The presentation's ATAC and RNA benchmarks with Scooby-2 (johahi/neurips-scooby-2) added next to Scooby.
Same peaks, genes, truths, normalisation and metrics as before (scooby_bench/score.py metrics):
  ATAC: Scooby's fold-3 S peaks; models as bmmc_fold3/plot_scatter_white.py
  RNA:  2,403 genes as bmmc_fold3/gene/rna_compare.py -e20, against Scooby's truth and against Bolero's truth
Table: across / deviation r, paired bootstrap (300) 95% CI of the difference to Scooby-2, plus the same scores after
dropping features that fall inside a 1 Mb AlphaGenome training window (fold_1 backbone trains on 1 Mb windows centred on
Borzoi folds 0,1,2,5,6,7; fold 3 is its validation fold).
usage: compare_scooby2.py  -> results/scooby2_{atac,rna,rna-bolero_truth}.tsv, figures/scooby2_*_{a,b}.{png,pdf,jpg}
"""
import os, glob, importlib.util, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap, to_rgb
B = "__BENCH_ROOT__"; R = f"{B}/bmmc_fold3"; GD = f"{R}/gene"; S2 = f"{B}/scooby2"


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


sc = mod("sc", f"{B}/scooby_bench/score.py"); sf = mod("sf", f"{R}/score_fold3.py"); rc = mod("rc", f"{GD}/rna_compare.py")
INK, GRID = "#222222", "#B8B8B8"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#555555", "font.size": 10,
                     "axes.titlesize": 10, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.transparent": False})
cmap_for = lambda c: LinearSegmentedColormap.from_list("m", [1 - (1 - np.array(to_rgb(c))) * 0.18, np.array(to_rgb(c)), np.array(to_rgb(c)) * 0.45])
S2_NAME, S2_COL = "Scooby-2 (published; AlphaGenome backbone)", "#B23A48"


def ag_train_window(chrom, s, e, half=524288):
    """True where [s, e) overlaps a 1 Mb window centred on a Borzoi train-fold region (AlphaGenome fold_1 training)"""
    bd = pd.read_csv("__BENCH_ROOT__/external/zemke_train/splits/sequences_human.bed.gz", sep="\t", header=None, names=["c", "s", "e", "f"])
    bd = bd[bd.f.isin([f"fold{i}" for i in (0, 1, 2, 5, 6, 7)])]
    out = np.zeros(len(chrom), bool)
    for c in np.unique(chrom):
        mid = np.sort(((bd.s + bd.e) // 2)[bd.c == c].values); ix = np.where(chrom == c)[0]
        if len(mid) == 0: continue
        # any window [mid-half, mid+half) overlapping [s, e): mid in (s-half, e+half)
        lo = np.searchsorted(mid, s[ix] - half, side="right"); hi = np.searchsorted(mid, e[ix] + half, side="left")
        out[ix] = hi > lo
    return out


def score_table(M, T, idx, keep_out, base_name):
    rng = np.random.default_rng(0); boots = [rng.choice(idx, len(idx), replace=True) for _ in range(300)]
    P0 = dict((nm, P) for nm, _, P, _ in M)[base_name]
    b0 = [sc.metrics(P0[b], T[b]) for b in boots]; rows = []
    clean = idx[~keep_out[idx]]
    for nm, _, P, _ in M:
        r = sc.metrics(P[idx], T[idx]); rcl = sc.metrics(P[clean], T[clean])
        row = dict(model=nm.replace("\n", " "), across_r=r["across_mean"], deviation_r=r["dev_r"],
                   across_r_no_AG_train_windows=rcl["across_mean"], deviation_r_no_AG_train_windows=rcl["dev_r"])
        if nm != base_name:
            bm = [sc.metrics(P[b], T[b]) for b in boots]
            da = np.array([x["across_mean"] - y["across_mean"] for x, y in zip(bm, b0)]); dd = np.array([x["dev_r"] - y["dev_r"] for x, y in zip(bm, b0)])
            row.update({"d_across_vs_Scooby-2_CI": f"[{np.percentile(da, 2.5):+.4f}, {np.percentile(da, 97.5):+.4f}]",
                        "d_dev_vs_Scooby-2_CI": f"[{np.percentile(dd, 2.5):+.4f}, {np.percentile(dd, 97.5):+.4f}]"})
        rows.append(row)
    return pd.DataFrame(rows), len(clean)


def draw(M, T, idx, unit, tag, title_a, title_b):
    res = [(nm, c, sc.metrics(P[idx], T[idx]), f) for nm, c, P, f in M]
    A = [x for x in res if x[3]]; Bd = [x for x in res if x[3] is True]
    hi = max(max(r["lp"].max(), r["lt"].max()) for _, _, r, _ in A) * 1.02
    fig, axs = plt.subplots(1, len(A), figsize=(5.2 * len(A), 5.4))
    for ax, (nm, c, r, _) in zip(axs, A):
        hb = ax.hexbin(r["lp"].ravel(), r["lt"].ravel(), gridsize=60, mincnt=1, cmap=cmap_for(c), norm=LogNorm(), linewidths=0, rasterized=True, extent=(0, hi, 0, hi))
        ax.plot([0, hi], [0, hi], color="#888888", lw=0.7, ls="--"); ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.set_title(nm); ax.set_xlabel("Predicted, log2(CPM+1)"); ax.set_ylabel("Observed, log2(CPM+1)")
        ax.text(0.03, 0.97, f"mean per-cell-type R = {r['across_mean']:.3f}\n{len(idx):,} {unit} x {T.shape[1]} cell types", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"))
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("points per hexagon (log scale)")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.suptitle(title_a, y=1.02); fig.tight_layout()
    [fig.savefig(f"{S2}/figures/scooby2_{tag}_a.{e}", dpi=170, bbox_inches="tight") for e in ("png", "pdf", "jpg")]; plt.close(fig)
    q = max(max(np.abs(r["dp"]).max(), np.abs(r["dt"]).max()) for _, _, r, _ in Bd) * 1.03
    fig, axs = plt.subplots(1, len(Bd), figsize=(5.2 * len(Bd), 5.4))
    for ax, (nm, c, r, _) in zip(axs, Bd):
        hb = ax.hexbin(r["dp"].ravel(), r["dt"].ravel(), gridsize=60, mincnt=1, cmap=cmap_for(c), norm=LogNorm(), linewidths=0, rasterized=True, extent=(-q, q, -q, q))
        ax.plot([-q, q], [-q, q], color="#888888", lw=0.7, ls="--")
        for v in (-1, 1): ax.axvline(v, color=GRID, lw=0.6); ax.axhline(v, color=GRID, lw=0.6)
        ax.set_xlim(-q, q); ax.set_ylim(-q, q); ax.set_aspect("equal"); ax.set_title(nm); ax.set_xlabel("Predicted deviation"); ax.set_ylabel("Observed deviation")
        ax.text(0.03, 0.97, f"Pearson R = {r['dev_r']:.3f}\nn = {r['dp'].size:,}", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"))
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("points per hexagon (log scale)")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.suptitle(title_b, y=1.02); fig.tight_layout()
    [fig.savefig(f"{S2}/figures/scooby2_{tag}_b.{e}", dpi=170, bbox_inches="tight") for e in ("png", "pdf", "jpg")]; plt.close(fig)


def main():
    os.makedirs(f"{S2}/figures", exist_ok=True); os.makedirs(f"{S2}/results", exist_ok=True)
    CT, rna, atac = sc.load()
    # ATAC
    PK, T = atac["feat"], atac["T"]
    M = [("Scooby (published)", "#D9822B", atac["scooby"], True),
         (S2_NAME, S2_COL, sf.load_scooby_like(f"{S2}/preds/tiles_*.npz", CT, len(PK)), True),
         ("Bolero retrained, no reference signal\n(trained and run DNA-only)", "#15918A", sf.load_retrained(f"{R}/preds/nosignal-clean-rep0-e20-none_*.npz", CT, len(PK)), True),
         ("Bolero retrained, with reference signal", "#3566B0", sf.load_retrained(f"{R}/preds/signal-clean-rep0-e20-ref_*.npz", CT, len(PK)), True),
         ("Bolero-10M (published, with reference signal;\nfold 3 SEEN in its training)", "#7A4FB8", sf.load_retrained(f"{R}/preds/b10m_bin_*.npz", CT, len(PK)), True),
         ("Dataset-average accessibility\n(no model; same for every cell type)", "#6E6E6E", atac["reference"], "a")]
    m = (PK.set == "S").values & np.isfinite(T).all(1)
    for _, _, P, _ in M: m &= np.isfinite(P).all(1)
    idx = np.where(m)[0]; print("ATAC peaks", len(idx), flush=True)
    out = ag_train_window(PK.Chromosome.values, PK.Start.values, PK.End.values)
    tab, ncl = score_table(M, T, idx, out, S2_NAME); tab["n_features"] = len(idx); tab["n_no_AG_train_windows"] = ncl
    tab.to_csv(f"{S2}/results/scooby2_atac.tsv", sep="\t", index=False); print(tab.round(4).to_string(index=False))
    draw(M, T, idx, "peaks", "atac", "(a) Across-peak comparison, ATAC, NeurIPS BMMC, Scooby's held-out peaks (fold 3)",
         "(b) Between-cell-type deviations (minus cell-type mean, minus peak mean), ATAC, same peaks")
    # RNA, both truths
    G = rna["feat"]; n = len(G)
    S2g = rc.load_scooby_genes(f"{S2}/preds/genes_*.npz", CT, n)
    gout = ag_train_window(G.Chromosome.values, G.Start.values.astype(int), G.Start.values.astype(int) + 196608)
    for BT in (False, True):
        T = rc.bolero_truth(CT, G) if BT else rna["T"]
        M = [("Scooby (published)", "#D9822B", rna["scooby"], True),
             (S2_NAME, S2_COL, S2g, True),
             ("Bolero retrained, no reference signal\n(trained and run DNA-only)", "#15918A", rc.load_gene(f"{GD}/preds/nosignal-e20-none_*.npz", CT, n), True),
             ("Bolero retrained, with reference signal", "#3566B0", rc.load_gene(f"{GD}/preds/signal-e20-ref_*.npz", CT, n), True),
             ("Bolero-10M (published, with reference signal;\nfold 3 SEEN in its training)", "#7A4FB8", rna["Bolero"], True),
             ("Dataset-average expression\n(no model; same for every cell type)", "#6E6E6E", rna["reference"], "a")]
        m = (G.set == "S").values & (G.bolero_fold.astype(str) == "3").values & np.isfinite(T).all(1)
        for _, _, P, _ in M: m &= np.isfinite(P).all(1)
        idx = np.where(m)[0]; tag = "rna-bolero_truth" if BT else "rna"; print(tag, "genes", len(idx), flush=True)
        tab, ncl = score_table(M, T, idx, gout, S2_NAME); tab["n_features"] = len(idx); tab["n_no_AG_train_windows"] = ncl
        tab.to_csv(f"{S2}/results/scooby2_{tag}.tsv", sep="\t", index=False); print(tab.round(4).to_string(index=False))
        tt = "; ground truth = whole-gene 10x counts (Bolero's definition)" if BT else "; ground truth = Scooby's definition (exon coverage in its 196 kb window)"
        draw(M, T, idx, "genes", tag, "(a) Across-gene comparison, RNA, NeurIPS BMMC, held-out fold-3 genes" + tt,
             "(b) Between-cell-type deviations (minus cell-type mean, minus gene mean), RNA, same genes" + tt)
    print("saved")


if __name__ == "__main__":
    main()
