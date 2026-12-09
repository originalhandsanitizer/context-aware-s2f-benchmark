"""Panel a in the original layout (left: x = Bolero prediction, right: x = observed matched control; y = observed
stimulated; five datasets overlaid in their colours), but with every held-out stimulated pseudobulk of every
dataset, each against its own matched control group. Four versions: RNA all training-fold genes, ATAC all
training-fold peaks, RNA DE genes only, ATAC DA peaks only (DESeq2 padj<0.05, |log2FC|>1, per unit; >= 5 per pseudobulk).
All points drawn, in random order so no dataset is painted over the others. Legend: pseudobulks, pooled r, median
per-pseudobulk r.
hicov=True: further restricted to the unit's high-coverage features (mean of stimulated and control raw counts
>= MINC UMIs / fragments per pseudobulk; hicov.py), with or without the DE restriction."""
import os, sys, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from de_figs import B, OUT, DS, LAB, COLD, TXT, GRID, corr, load_module, de_sets, apply_theme


def hicov_masks(mod, minc):
    """(dataset, cls, group) -> pd.Series(bool) over the scored training-fold features (same rule as hicov.py)"""
    out = {}
    for d in DS:
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units{os.environ.get('UNITS', '')}.tsv", sep="\t", keep_default_na=False)
        z = np.load(f"{OUT}/counts/{d}{'_pb_counts_RNA' if mod == 'RNA' else '_pb_counts'}{'_test' if os.environ.get('STIM_FOLD') == 'test' else ''}.npz")
        C = pd.DataFrame(z["counts"], index=z["pseudobulk"], columns=z["peaks"])
        for (k, g), u in U.groupby(["cls", "group"]):
            ctrl = sorted({q for s in u.ctrl_all for q in s.split("|")})
            out[(d, k, g)] = pd.Series(0.5 * (C.loc[u.pseudobulk].values.mean(0) + C.loc[ctrl].values.mean(0)) >= minc, index=C.columns)
    return out


def main(mod, de_only, hicov=False, minc=20):
    sdir = "stim_rna" if mod == "RNA" else "stim_atac"
    feat = "gene" if mod == "RNA" else "peak"; what = "expression" if mod == "RNA" else "accessibility"
    tag = f"{mod}_{'DE' if de_only else 'all'}" + (f"_hicov{minc}" if hicov else "") + os.environ.get("UNITS", "") + os.environ.get("MTAG", "")
    cache = f"{OUT}/cache/panel_a_merged_{tag}.joblib"                  # plotted data; REPLOT=1 redraws from it in seconds
    if os.environ.get("REPLOT") and os.path.exists(cache):
        X, info, ds = joblib.load(cache)
    else:
        sc = load_module(f"{B}/{sdir}/score.py")
        t, store = sc.score_set(os.environ.get("STIM_FOLD", "train"))      # train: seen DNA; test: held-out DNA
        sets = de_sets(mod) if de_only else None
        HC = hicov_masks(mod, minc) if hicov else None
        pts = {d: {"a1": [], "a2": [], "y": []} for d in DS}; info = {d: [] for d in DS}
        for _, r in t.iterrows():
            v = store[(r.dataset, r.pseudobulk)]
            if de_only:
                m = np.isin(np.asarray(v["genes"]).astype(str), list(sets.get((r.dataset, r.cls, r.group), set())))
                if m.sum() < 5: continue
            else:
                m = np.ones(len(v["y"]), bool)
            if hicov:
                m = m & HC[(r.dataset, r.cls, r.group)].reindex(np.asarray(v["genes"]).astype(str)).fillna(False).values.astype(bool)
                if m.sum() < 5: continue
            pts[r.dataset]["a1"].append(v["a1"][m]); pts[r.dataset]["a2"].append(v["a3"][m]); pts[r.dataset]["y"].append(v["y"][m])  # a2 = copy of matched control
            info[r.dataset].append(dict(r_a1=corr(v["a1"][m], v["y"][m]), r_a2=corr(v["a3"][m], v["y"][m])))
        ds = [d for d in DS if pts[d]["y"]]
        X = {d: {k: np.concatenate(x) for k, x in pts[d].items()} for d in ds}
        os.makedirs(f"{OUT}/cache", exist_ok=True); joblib.dump((X, info, ds), cache)
    ndp = sum(len(X[d]["y"]) for d in ds)
    order = np.random.default_rng(0).permutation(ndp)
    allc = np.concatenate([[COLD[d]] * len(X[d]["y"]) for d in ds])[order]
    s, al = (6, 0.45) if ndp < 2e5 else (2, 0.25)
    hi = max(max(X[d]["a1"].max(), X[d]["a2"].max(), X[d]["y"].max()) for d in ds) * 1.03
    apply_theme()
    fig, axs = plt.subplots(1, 3, figsize=(17.5, 5.8))
    Y = np.concatenate([X[d]["y"] for d in ds])[order]
    for ax, k, title, xl in zip(axs[:2], ("a1", "a2"),
                                ["a1 · x = Bolero prediction for the stimulated pseudobulk", "a2 · x = observed matched control (copy, no model)"],
                                ["Bolero prediction, stimulated (log1p CPM)", "Observed matched control (log1p CPM)"]):
        ax.scatter(np.concatenate([X[d][k] for d in ds])[order], Y, s=s, c=allc, alpha=al, lw=0, rasterized=True)
        for d in ds:
            I = pd.DataFrame(info[d])
            ax.scatter([], [], s=40, color=COLD[d], label=f"{LAB[d]} ({len(I)} pseudobulks): pooled r = {corr(X[d][k], X[d]['y']):.3f}, "
                                                          f"median r = {I[f'r_{k}'].median():.3f}, mean r = {I[f'r_{k}'].mean():.3f}")
        ax.plot([0, hi], [0, hi], color=GRID, ls="--", lw=0.8)
        ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal", adjustable="box")
        allr = np.concatenate([pd.DataFrame(info[d])[f"r_{k}"].values for d in ds])
        ax.text(0.97, 0.03, f"mean r = {np.nanmean(allr):.3f}\n({len(allr)} pseudobulks)", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=12, fontweight="bold")
        ax.set_title(title, fontsize=10); ax.set_xlabel(xl); ax.legend(fontsize=7, frameon=False, loc="upper left", handletextpad=0.3)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Observed, stimulated (log1p CPM)"); axs[1].set_ylabel("Observed, stimulated (log1p CPM)")
    # third panel: one point per pseudobulk, r of a2 (copy) vs r of a1 (Bolero)
    ax = axs[2]; R = pd.concat([pd.DataFrame(info[d]).assign(d=d) for d in ds])
    lo = min(R.r_a1.min(), R.r_a2.min()); lo = lo - 0.03 * (1 - lo)
    for d in ds:
        x = R[R.d == d]; ax.scatter(x.r_a2, x.r_a1, s=14, color=COLD[d], alpha=0.75, lw=0,
                                    label=f"{LAB[d]} ({len(x)}): mean r, a1 {x.r_a1.mean():.3f} vs a2 {x.r_a2.mean():.3f}")
    ax.plot([lo, 1], [lo, 1], color=GRID, ls="--", lw=0.8); ax.set_xlim(lo, 1); ax.set_ylim(lo, 1); ax.set_aspect("equal", adjustable="box")
    ax.text(0.97, 0.03, f"mean r: a1 {R.r_a1.mean():.3f} vs a2 {R.r_a2.mean():.3f}\nBolero > copy in {(R.r_a1 > R.r_a2).mean():.1%} of {len(R)} pseudobulks",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=12, fontweight="bold")
    ax.set_xlabel("r, a2 (copy of matched control)"); ax.set_ylabel("r, a1 (Bolero prediction)")
    ax.set_title("per pseudobulk: r of a1 vs r of a2", fontsize=10); ax.legend(fontsize=7, frameon=False, loc="upper left", handletextpad=0.3)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    sel = f"DE {feat}s of each unit only (DESeq2 padj<0.05, |log2FC|>1)" if de_only else f"all training-fold {feat}s"
    if hicov: sel = f"high-coverage ({'' if not de_only else 'DE '}{feat}s with mean stimulated/control raw count >= {minc} {'UMIs' if mod == 'RNA' else 'fragments'} per pseudobulk)" + (" + DESeq2 padj<0.05, |log2FC|>1" if de_only else "")
    fig.suptitle(os.environ.get("SETTING", "") + f"a  {mod}: y = observed stimulated {what}, one point per {feat} per pseudobulk; all held-out stimulated pseudobulks, "
                 f"each vs its own matched control\n{sel}; median / mean r = per-pseudobulk r, median / mean over pseudobulks; right: one point per pseudobulk", fontsize=10)
    fig.tight_layout()
    [fig.savefig(f"{OUT}/figures/panel_a_merged_{tag}.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig); print(tag, ndp, "points", {d: len(info[d]) for d in ds}, flush=True)


if __name__ == "__main__":
    for mod in ("RNA", "ATAC"):
        for de in (False, True):
            main(mod, de)
