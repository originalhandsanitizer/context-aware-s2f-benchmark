"""Panel b (MOD=RNA or ATAC) restricted to high-coverage genes / peaks, plus split-half noise ceilings on the same peak sets.

High coverage, per unit (dataset x cell class x stimulated group): A = mean over the unit's held-out stimulated
pseudobulks of the raw fragment count + mean over its matched control pseudobulks, halved (an MA-plot 'A' value, so
the selection does not favour up or down changes); keep peaks with A >= MINC fragments per pseudobulk.
Two peak sets: hicov (all high-coverage training-fold peaks) and hicov_DE (those that are also DA in DESeq2,
padj < 0.05, |log2FC| > 1). Pseudobulks with < 5 peaks in the set are dropped, as before.

Ceiling (stim_ceiling/ceilings.py, metacell version): the unit's stimulated and control metacells are split in two
independently, 100 times; r between the two half-unit LFCs on the peak set, Spearman-Brown corrected = reliability
of the full-depth unit LFC. A perfect model reaches r = sqrt(reliability) against it. Model, same unit level:
r between Bolero's unit LFC (mean prediction over the unit's pseudobulks vs over its control pseudobulks) and the
full-depth observed unit LFC, on the same peaks.
"""
import os, sys, collections, joblib, numpy as np, pandas as pd, anndata as ad, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
B = "__BENCH_ROOT__"
sys.path.insert(0, f"{B}/bench"); sys.path.insert(0, f"{B}/stim_ceiling")
from prep_hard import units_for
from ceilings import read_rows, ceilings, matched_control, SNAP
from de_figs import OUT, DS, LAB, COLD, TXT, GRID, corr, load_module, de_sets, hexcmap, apply_theme
MINC = float(os.environ.get("MINC", 20))
MOD = os.environ.get("MOD", "ATAC")
FEAT = "gene" if MOD == "RNA" else "peak"; SDIR = "stim_rna" if MOD == "RNA" else "stim_atac"
CFILE = "_pb_counts_RNA" if MOD == "RNA" else "_pb_counts"
UNITS = os.environ.get("UNITS", "")
TAG = f"hicov{int(MINC)}{UNITS}{os.environ.get('MTAG', '')}"   # MTAG: output tag for another model


def masks():
    """(dataset, cls, group) -> boolean mask over the scored training-fold peaks"""
    out = {}
    for d in DS:
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units{UNITS}.tsv", sep="\t", keep_default_na=False)
        z = np.load(f"{OUT}/counts/{d}{CFILE}.npz"); C = pd.DataFrame(z["counts"], index=z["pseudobulk"], columns=z["peaks"])
        for (k, g), u in U.groupby(["cls", "group"]):
            ctrl = sorted({q for s in u.ctrl_all for q in s.split("|")})
            out[(d, k, g)] = pd.Series(0.5 * (C.loc[u.pseudobulk].values.mean(0) + C.loc[ctrl].values.mean(0)) >= MINC, index=C.columns)
    return out


def ceiling_table(M, de):
    sc = load_module(f"{B}/{SDIR}/score.py")
    rows = []
    for d in DS:
        f, units, _, _ = units_for(d)
        lab = collections.defaultdict(list)
        for u in units:
            lab[(u["cls"], u["grp"], u["is_ctrl"])] += u["metacells"]
        U, T, pred = sc.load(d, "train"); feats = np.asarray(T["genes"]).astype(str)
        mcs = sorted({m for v in lab.values() for m in v})
        if MOD == "RNA":
            path = f"{SNAP}/metacell/adata/gene/{d}.meta_cell.gene_count.h5ad"
            var = ad.read_h5ad(path, backed="r").var_names.str.split(".").str[0]
            Cm, tot = read_rows(path, mcs, pd.Series(np.arange(len(var)), index=var).loc[feats].values)   # CPM over all genes, like the truth
        else:
            Cm, _ = read_rows(f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad", mcs, feats.astype(int))
            tot = Cm.sum(1)                                                                                # CPM over the scored peaks
        mi = {m: i for i, m in enumerate(mcs)}
        for (k, g), uu in U.groupby(["cls", "group"]):
            sm = [mi[m] for m in lab.get((k, g, False), []) if m in mi]
            cm = [mi[m] for c in matched_control(d, g) for m in lab.get((k, c, True), []) if m in mi]
            if len(sm) < 2 or len(cm) < 2: continue
            hc = M[(d, k, g)].reindex(feats).fillna(False).values.astype(bool)
            sets = {"all": np.ones(len(feats), bool), "hicov": hc, "hicov_DE": hc & np.isin(feats, list(de.get((d, k, g), set())))}
            prof = lambda ix: Cm[ix].sum(0) / tot[ix].sum() * 1e6
            S, Cc = prof(sm), prof(cm); Lo = np.log2((S + 1) / (Cc + 1))
            ps = [p for p in uu.pseudobulk if p in pred.columns]
            ctrl = sorted({q for s in uu.ctrl_pred for q in s.split("|") if q in pred.columns})
            P, Pc = np.clip(pred[ps].values, 0, None).mean(1), np.clip(pred[ctrl].values, 0, None).mean(1); Lp = np.log2((P + 1) / (Pc + 1))
            for nm, m in sets.items():
                if m.sum() < 5: continue
                c = ceilings(Cm, tot, [np.array([i]) for i in sm], [np.array([i]) for i in cm], m)
                rows.append(dict(dataset=d, cls=k, group=g, peak_set=nm, n_peaks=int(m.sum()), n_mc_stim=len(sm), n_mc_ctrl=len(cm),
                                 ceiling=c["ceil_lfc_expr"], model_r=corr(Lp[m], Lo[m])))
        print("ceiling", d, flush=True)
    t = pd.DataFrame(rows)
    t["max_r"] = np.sqrt(t.ceiling.clip(lower=0)); t["frac_of_max"] = t.model_r / t.max_r.where(t.max_r > 0)
    t.to_csv(f"{OUT}/{MOD.lower()}_{TAG}_ceilings_units.tsv", sep="\t", index=False, float_format="%.4f")
    s = t.groupby(["peak_set", "dataset"]).agg(units=("cls", "size"), median_peaks=("n_peaks", "median"), ceiling=("ceiling", "median"),
                                               max_r=("max_r", "median"), model_r=("model_r", "median"), frac_of_max=("frac_of_max", "median"))
    s.to_csv(f"{OUT}/{MOD.lower()}_{TAG}_ceilings_summary.tsv", sep="\t", float_format="%.3f")
    print(s.round(3).to_string(), flush=True)
    return t


def panel_b(M, de, ce, de_only):
    nm = "hicov_DE" if de_only else "hicov"
    cache = f"{OUT}/cache/panel_b_{MOD}_{'DE_' if de_only else ''}{TAG}.joblib"   # plotted data; REPLOT=1 redraws from it
    if os.environ.get("REPLOT") and os.path.exists(cache):
        data, npb, mean_r = joblib.load(cache)
    else:
        sc = load_module(f"{B}/{SDIR}/score.py")
        t, store = sc.score_set("train")
        data, npb, mean_r = {}, {}, {}
        for d in DS:
            P, O, n, rs = [], [], 0, []
            for _, r in t[t.dataset == d].iterrows():
                v = store[(d, r.pseudobulk)]; feats = np.asarray(v["genes"]).astype(str)
                m = M[(d, r.cls, r.group)].reindex(feats).fillna(False).values.astype(bool)
                if de_only: m &= np.isin(feats, list(de.get((d, r.cls, r.group), set())))
                if m.sum() < 5: continue
                P.append(v["prd"][m]); O.append(v["obs"][m]); n += 1; rs.append(corr(v["prd"][m], v["obs"][m]))
            if n: data[d] = (np.concatenate(P), np.concatenate(O)); npb[d] = n; mean_r[d] = float(np.nanmean(rs))
        os.makedirs(f"{OUT}/cache", exist_ok=True); joblib.dump((data, npb, mean_r), cache)
    lim = max(np.abs(np.r_[x, y]).max() for x, y in data.values()) * 1.03
    tk = np.arange(-np.floor(lim / 2) * 2, lim + 1e-9, 2)
    apply_theme()
    fig, axs = plt.subplots(1, len(data), figsize=(5.6 * len(data), 5.4), squeeze=False); axs = axs[0]
    for j, (d, (prd, obs)) in enumerate(data.items()):
        ax = axs[j]; ax.set_aspect("equal", adjustable="box"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        div = make_axes_locatable(ax)
        axt = div.append_axes("top", size="16%", pad=0.05, sharex=ax); axr = div.append_axes("right", size="16%", pad=0.05, sharey=ax)
        cax = div.append_axes("right", size="5%", pad=0.25)
        cmap = hexcmap(d)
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
        c = ce[(ce.dataset == d) & (ce.peak_set == nm)]
        ax.text(0.97, 0.03, f"pooled r = {corr(prd, obs):.2f}, slope = {slope:.2f}\nmean r = {mean_r[d]:.2f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=11, fontweight="bold")
        ax.text(0.03, 0.97, f"unit level, median of {len(c)} units:\nceiling = {c.ceiling.median():.2f}\nmax r = {c.max_r.median():.2f}\n"
                f"Bolero r = {c.model_r.median():.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=8.5)
        cb = fig.colorbar(hb, cax=cax); cb.set_label(f"({FEAT}, pseudobulk) pairs per hexagon", fontsize=7.5); cb.outline.set_edgecolor(GRID)
        axt.set_title(f"{LAB[d]}  ({npb[d]} pseudobulks)", fontsize=10)
        ax.set_xlabel("Predicted LFC (log2)")
        if j == 0: ax.set_ylabel("Observed LFC (log2)")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    unit_ = "UMIs" if MOD == "RNA" else "fragments"
    sel = f"high-coverage DE {FEAT}s of each unit (DESeq2 padj<0.05, |log2FC|>1)" if de_only else f"high-coverage {FEAT}s of each unit"
    fig.suptitle(os.environ.get("SETTING", "") + f"b  {MOD}: {sel}; high coverage = mean of stimulated and control raw counts >= {int(MINC)} {unit_} per pseudobulk; "
                 f"each point = one {FEAT} in one held-out pseudobulk;\nline = least-squares fit; same scale and range on both axes | "
                 "top left: metacell split-half ceiling (100 splits, Spearman-Brown), max r = sqrt(ceiling), Bolero r at the same unit level",
                 y=1.04, fontsize=10)
    [fig.savefig(f"{OUT}/figures/panel_b_{MOD}_{'DE_' if de_only else ''}{TAG}.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig); print("panel b", nm, npb, flush=True)


if __name__ == "__main__":
    if os.environ.get("REPLOT"):                                   # redraw from the caches and the saved ceilings
        M = de = None; ce = pd.read_csv(f"{OUT}/{MOD.lower()}_{TAG}_ceilings_units.tsv", sep="\t")
    else:
        M = masks(); de = de_sets(MOD)
        for d in DS:
            k = [v.sum() for (dd, _, _), v in M.items() if dd == d]
            print(d, f"high-coverage {FEAT}s per unit, median", int(np.median(k)), "of", len(next(v for (dd, _, _), v in M.items() if dd == d)), flush=True)
        ce = ceiling_table(M, de)
    panel_b(M, de, ce, False)
    if os.environ.get("PANEL_B_DE", "1") == "1":
        panel_b(M, de, ce, True)
