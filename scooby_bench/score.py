"""scooby Fig. 2 (c-e) metrics and plots for scooby and Bolero, RNA (genes) and ATAC (peaks).

For each gene/peak set (S = scooby-held-out fold3, B = Bolero-held-out fold1), on the features both models
predict:
  normalise   every cell-type column (truth and each model) to 1e6 over the features scored, so the
              log2(x + 1) pseudocount means the same thing for every column (scooby's raw sums and
              Bolero's per-5M-fragment / CPM outputs live on different scales). Without it, (b) rewards
              depth alone: a null with one shared profile scaled by each cell type's depth scores 0.41 on
              scooby's test genes at the paper's scale (scooby 0.53), and 0.01 after normalising.
  (a) across features: Pearson of log2(pred+1) vs log2(obs+1) within each cell type (Fig. 2d)
  (b) between-cell-type deviations: log matrix minus each cell type's mean across features, then
      minus each feature's mean across cell types; one Pearson over all entries (Fig. 2e)
Also reported: scooby with the paper's raw scale (no column normalisation) as a reproduction check.
"""
import os, glob, joblib, pyBigWig, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap

R = "__BENCH_ROOT__/scooby_bench"
SETS, OUT, FIG = f"{R}/sets", f"{R}/out", f"{R}/figures"
SNAP = "__BENCH_ROOT__/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
TXT, GRID = "#D4D4D4", "#77828F"
COL = {"scooby": "#E0A44C", "Bolero": "#5E87C9"}
SETNAME = {"S": "scooby test genes (fold3; Bolero trained on it)", "B": "Bolero test genes (fold1; scooby trained on it)"}
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT,
                     "axes.edgecolor": GRID, "font.size": 10, "axes.titlesize": 10, "savefig.transparent": True})


def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def cpm(x):
    return x / x.sum(0, keepdims=True) * 1e6


def metrics(P, T, norm=True):
    lp, lt = (np.log2(cpm(P) + 1), np.log2(cpm(T) + 1)) if norm else (np.log2(P + 1), np.log2(T + 1))
    per_ct = np.array([corr(lp[:, j], lt[:, j]) for j in range(P.shape[1])])
    dc = lambda m: (m - m.mean(0, keepdims=True)) - (m - m.mean(0, keepdims=True)).mean(1, keepdims=True)
    dp, dt = dc(lp), dc(lt)
    dev = corr(dp.ravel(), dt.ravel()) if np.abs(dp).max() > 0 else np.nan
    return dict(per_ct=per_ct, across_mean=per_ct.mean(), dev_r=dev,
                lp=lp, lt=lt, dp=dp, dt=dt)


# Bolero pseudobulks are neighbourhoods labelled by majority vote; use only those whose cells are >= 90% of their
# label: 100% pure (304 of 369; every cell type keeps >= 1, CD16 Mono and ILC only 1), so a cell type's prediction is not mixed with its neighbours
_pur = pd.read_csv(f"{SETS}/bolero_pseudobulk_purity.tsv", sep="\t")
PURE = set(_pur.pseudobulk[_pur.purity >= 0.9999])                 # 100% of cells carry the label


def load():
    G = pd.read_pickle(f"{SETS}/genes.pkl"); T = np.load(f"{SETS}/rna_truth.npy")
    sg = sorted(glob.glob(f"{OUT}/scooby_genes_*.npz")); z = [np.load(f, allow_pickle=True) for f in sg]
    CT = list(z[0]["celltypes"])
    Ps = np.full(T.shape, np.nan)
    for q in z: Ps[q["idx"]] = q["pred"]
    # Bolero: all NeurIPSBMMC pseudobulks (first run bolero_gene_k = 117 states, second run bolero_gene2_k = the other 252,
    # same gene shards); per cell type = mean over all of its pseudobulks
    gene_cols = []
    for k in range(20):
        parts = [np.load(f, allow_pickle=True) for f in (f"{OUT}/bolero_gene_{k}.npz", f"{OUT}/bolero_gene2_{k}.npz") if os.path.exists(f)]
        if not parts: continue
        assert all((q["gene_id"] == parts[0]["gene_id"]).all() for q in parts)
        nm = np.concatenate([q["names"] for q in parts]); keep = np.isin(nm, list(PURE))
        gene_cols.append((parts[0]["gene_id"], np.concatenate([q["pred"] for q in parts], 1)[:, keep], np.concatenate([q["celltype"] for q in parts])[keep]))
    ctb = gene_cols[0][2]; assert all((c[2] == ctb).all() for c in gene_cols)
    gid = np.concatenate([c[0] for c in gene_cols]); pb = np.concatenate([c[1] for c in gene_cols])
    N_BOLERO_STATES = len(ctb)
    agg = np.stack([pb[:, ctb == c].mean(1) for c in CT], 1)               # mean over the cell type's pseudobulks
    Pb = pd.DataFrame(agg, index=gid).reindex(G.gene_id).values
    # cell-type-agnostic reference: Bolero's NeurIPSBMMC gene reference (log1pCPM of the background pseudobulk)
    ref = pd.Series(joblib.load(f"{SNAP}/gene_data/NeurIPSBMMC+None.cond_pseudobulk.log1pCPM.reference.joblib.gz"))
    rb = np.expm1(ref.reindex(G.gene_id).values)
    rna = dict(feat=G, T=T, scooby=Ps, Bolero=Pb, reference=np.repeat(rb[:, None], len(CT), 1))

    PK = pd.read_csv(f"{SETS}/peaks.tsv", sep="\t"); A = np.load(f"{SETS}/atac_truth.npy")
    Pa = np.full(A.shape, np.nan)
    for f in glob.glob(f"{OUT}/scooby_tiles_*.npz"):
        q = np.load(f); Pa[q["pid"]] = q["pred"]
    Pab = np.full(A.shape, np.nan)
    for k in range(10):
        parts = [np.load(f, allow_pickle=True) for f in (f"{OUT}/bolero_atac_{k}.npz", f"{OUT}/bolero_atac2_{k}.npz") if os.path.exists(f)]
        if not parts: continue
        assert all((q["peak_id"] == parts[0]["peak_id"]).all() for q in parts)
        nm = np.concatenate([q["names"] for q in parts]); keep = np.isin(nm, list(PURE))
        pr_ = np.concatenate([q["pred_bin"] for q in parts], 0)[keep]; cts = np.concatenate([q["celltype"] for q in parts])[keep]
        Pab[parts[0]["peak_id"]] = np.stack([pr_[cts == c].mean(0) for c in CT], 1)
    bw = pyBigWig.open(f"{SNAP}/reference_bigwig/NeurIPSBMMC/reference.bw")       # the signal Bolero is given
    ra = np.array([bw.stats(r.Chromosome, int(r.Start), int(r.End), type="sum", exact=True)[0] or 0.0 for r in PK.itertuples()])
    atac = dict(feat=PK, T=A, scooby=Pa, Bolero=Pab, reference=np.repeat(ra[:, None], len(CT), 1))
    return CT, rna, atac


def hexpanel(ax, x, y, color, title, note, lim=None, lines=False):
    cmap = LinearSegmentedColormap.from_list("m", ["#29313A", color, "#F5F5F5"])
    hb = ax.hexbin(x, y, gridsize=70, mincnt=1, cmap=cmap, norm=LogNorm(), linewidths=0, rasterized=True,
                   extent=None if lim is None else (lim[0], lim[1], lim[0], lim[1]))
    if lim is not None:
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.plot(lim, lim, color=GRID, lw=0.6, ls="--")
    if lines:
        for v in (-1, 1):
            ax.axvline(v, color=GRID, lw=0.5); ax.axhline(v, color=GRID, lw=0.5)
    ax.set_title(title, color=TXT)
    ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", ha="left", color=TXT, fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1E242B", alpha=0.85, edgecolor="none"))
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    cb = ax.figure.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("points per hexagon (log scale)", color=TXT); cb.outline.set_edgecolor(GRID)
    return hb


def full_lim(x, y, symmetric=False):
    """axis range that shows every point"""
    if symmetric:
        q = max(np.abs(x).max(), np.abs(y).max()) * 1.03
        return (-q, q)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    pad = (hi - lo) * 0.02
    return (lo - pad, hi + pad)


def main():
    import os
    os.makedirs(FIG, exist_ok=True)
    CT, rna, atac = load()
    rows, store = [], {}
    hvg = set(joblib.load(f"{SNAP}/gene_data/NeurIPSBMMC+None.top15000_hvg.joblib"))
    for mod, d in (("RNA", rna), ("ATAC", atac)):
        for s in (("S", "B", "S_hvg", "B_hvg") if mod == "RNA" else ("S", "B")):
            sel = (d["feat"]["set"] == s[0]).values
            if s.endswith("_hvg"):                  # genes Bolero's gene head was trained on (in other folds)
                sel &= d["feat"]["gene_id"].isin(hvg).values
            ok = sel & np.isfinite(d["scooby"]).all(1) & np.isfinite(d["Bolero"]).all(1)
            T = d["T"][ok]
            ok_t = T.sum(1) > 0                                                  # drop features with no reads at all
            T = T[ok_t]
            for m in ("scooby", "Bolero", "reference"):
                P = np.nan_to_num(np.clip(d[m][ok][ok_t], 0, None))
                r = metrics(P, T)
                if m == "reference":
                    r["dev_r"] = np.nan                      # constant across cell types: no deviations to score
                store[(mod, s, m)] = r
                rows.append(dict(modality=mod, set=s, model=m, n_features=len(T), n_celltypes=len(CT),
                                 across_mean_r=r["across_mean"], across_median_r=np.median(r["per_ct"]),
                                 across_min_r=r["per_ct"].min(), deviation_r=r["dev_r"]))
                if m == "scooby":
                    rr = metrics(P, T, norm=False)
                    rows.append(dict(modality=mod, set=s, model="scooby (paper scale)", n_features=len(T), n_celltypes=len(CT),
                                     across_mean_r=rr["across_mean"], across_median_r=np.median(rr["per_ct"]),
                                     across_min_r=rr["per_ct"].min(), deviation_r=rr["dev_r"]))
            # depth-only null: one shared profile (truth averaged over cell types after depth scaling), times each
            # cell type's depth. It carries no cell-type information; on the paper's raw scale it still scores
            # deviations, because log2(x + 1) compresses low counts more in shallow (few-cell) cell types for
            # both prediction and truth
            depth = T.sum(0); null = np.outer((T / depth).mean(1), depth)
            for norm, lab in ((False, "null: shared profile x depth (paper scale)"), (True, "null: shared profile x depth")):
                rr = metrics(null, T, norm=norm)
                rows.append(dict(modality=mod, set=s, model=lab, n_features=len(T), n_celltypes=len(CT),
                                 across_mean_r=rr["across_mean"], across_median_r=np.median(rr["per_ct"]),
                                 across_min_r=rr["per_ct"].min(), deviation_r=rr["dev_r"]))
            print(mod, s, "features", sel.sum(), "scored", len(T), flush=True)
    tab = pd.DataFrame(rows); tab.to_csv(f"{R}/fig2_metrics.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 200); print(tab.round(3).to_string(index=False))
    per = pd.DataFrame({f"{mod}|{s}|{m}": v["per_ct"] for (mod, s, m), v in store.items()}, index=CT)
    COL["reference"] = "#9B9A97"
    per.to_csv(f"{R}/fig2_per_celltype.tsv", sep="\t", float_format="%.4f")

    # (a) across features and (b) deviations: one figure each per modality; columns = set x model
    for kind in ("a", "b"):
        fig, axs = plt.subplots(2, 4, figsize=(19, 8.4))
        for i, mod in enumerate(("RNA", "ATAC")):
            for k, (s, m) in enumerate([(s, m) for s in ("S", "B") for m in ("scooby", "Bolero")]):
                r = store[(mod, s, m)]; ax = axs[i, k]
                if kind == "a":
                    x, y = r["lp"].ravel(), r["lt"].ravel()
                    hexpanel(ax, x, y, COL[m], f"{m} | {mod} | set {s}",
                             f"mean per-cell-type R = {r['across_mean']:.3f}\nn = {len(r['lp']):,} x {len(CT)}", lim=full_lim(x, y))
                    ax.set_xlabel("Predicted, log2(CPM+1)"); ax.set_ylabel("Observed, log2(CPM+1)")
                else:
                    x, y = r["dp"].ravel(), r["dt"].ravel()
                    hexpanel(ax, x, y, COL[m], f"{m} | {mod} | set {s}",
                             f"Pearson R = {r['dev_r']:.3f}\nn = {x.size:,}", lim=full_lim(x, y, symmetric=True), lines=True)
                    ax.set_xlabel("Predicted deviation"); ax.set_ylabel("Observed deviation")
        ttl = ("(a) Across-gene comparison (ATAC row: across peaks)" if kind == "a"
               else "(b) Between-cell-type deviations (minus cell-type mean, minus gene (ATAC: peak) mean)")
        fig.suptitle(ttl + "\nset S: " + SETNAME["S"] + "   |   set B: " + SETNAME["B"], color=TXT, fontsize=10)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(f"{FIG}/fig2{kind}_scatter.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # per-cell-type R (Fig. 2d analogue)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for i, mod in enumerate(("RNA", "ATAC")):
        ax = axs[i]; pos = 0; ticks = []
        for s in ("S", "B"):
            for m in ("scooby", "Bolero", "reference"):
                v = store[(mod, s, m)]["per_ct"]
                ax.scatter(pos + np.random.default_rng(0).uniform(-0.15, 0.15, len(v)), v, s=12, color=COL[m], alpha=0.85, lw=0)
                ax.hlines(v.mean(), pos - 0.3, pos + 0.3, color=TXT, lw=1)
                ticks.append((pos, f"{m if m != 'reference' else 'ref. track'}\nset {s}")); pos += 1
            pos += 0.5
        ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks])
        ax.set_title(f"{mod}: across-{'gene' if mod == 'RNA' else 'peak'} Pearson R per cell type (line = mean)")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Pearson R")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{FIG}/fig2d_per_celltype.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
