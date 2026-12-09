"""Do stimulated and control pseudobulks of a cell type occupy different regions of the embedding? Standard metrics.

Pseudobulks: metacell-disjoint subsets (largest independent set over shared metacells, as in stim_rna/prep.py), chosen
separately for the control and the stimulated pseudobulks of each cell type, so no two points share cells.

Per dataset x cell type x representation (input 30-d PMultiVI; Bolero e 512-d), in the full space:
  E-distance   scPerturb (Peidli et al. 2024): E = 2 mean d(C,S) - mean d(C,C) - mean d(S,S), Euclidean, off-diagonal
               means; 0 = same distribution. E-test p = label-permutation test (500 permutations).
  Augur AUC    Skinnider et al. 2021: random-forest classifier stimulated vs control, 3-fold CV AUC, on class-balanced
               subsamples (20 per class, or the smaller group size), mean over 50 subsamples. 0.5 = indistinguishable.
  ASW          silhouette width of the control/stimulated labelling (scIB): -1..1, 0 = no separation.
The histograms (distance of each pseudobulk to the control centre; control = leave-one-out) are kept for the eye only.
Outputs ctrl_vs_stim_sep_{input,e}.{png,svg}, ctrl_vs_stim_sep.tsv
"""
import os, sys, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, silhouette_score
B = "__BENCH_ROOT__"
sys.path.insert(0, f"{B}/state_viz")
from state_viz import SNAP, DS, LAB, TXT, GRID
from ctrl_vs_stim import load, COLD, OUT
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT,
                     "axes.edgecolor": GRID, "font.size": 9, "savefig.transparent": True})
NPERM, NSUB, PERCLASS = 500, 50, 20


def independent_set(sets, cands, seed_count=30):
    def greedy(order):
        used, keep = set(), []
        for p in order:
            if not (sets[p] & used): keep.append(p); used |= sets[p]
        return keep
    deg = {p: sum(1 for q in cands if q != p and sets[p] & sets[q]) for p in cands}
    orders = [sorted(cands, key=lambda p: (deg[p], len(sets[p]), p))]
    orders += [list(np.random.default_rng(s).permutation(cands)) for s in range(seed_count)]
    return sorted(max((greedy(o) for o in orders), key=len))


def dist_to_ctrl(C, S):
    n = len(C); tot = C.sum(0)
    dc = np.array([np.linalg.norm(C[i] - (tot - C[i]) / (n - 1)) for i in range(n)])
    return dc, np.linalg.norm(S - C.mean(0), axis=1)


def edist(D, y):
    c, s = y == 0, y == 1; nc, ns = c.sum(), s.sum()
    mcc = D[np.ix_(c, c)].sum() / (nc * (nc - 1)); mss = D[np.ix_(s, s)].sum() / (ns * (ns - 1))
    return 2 * D[np.ix_(c, s)].mean() - mcc - mss


def etest(Z, y, rng):
    D = cdist(Z, Z); e = edist(D, y)
    null = np.array([edist(D, rng.permutation(y)) for _ in range(NPERM)])
    return e, (float((null >= e).sum()) + 1) / (NPERM + 1)


def augur_auc(C, S, rng):
    n = min(PERCLASS, len(C), len(S)); k = 3 if n >= 3 else 2; aucs = []
    for _ in range(NSUB):
        X = np.r_[C[rng.choice(len(C), n, replace=False)], S[rng.choice(len(S), n, replace=False)]]
        y = np.r_[np.zeros(n), np.ones(n)]; pr = np.zeros(2 * n)
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=int(rng.integers(1 << 31))).split(X, y):
            rf = RandomForestClassifier(100, random_state=int(rng.integers(1 << 31))).fit(X[tr], y[tr]); pr[te] = rf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, pr))
    return float(np.mean(aucs))


def main():
    data = joblib.load(f"{OUT}/cache_embeddings.joblib") if os.path.exists(f"{OUT}/cache_embeddings.joblib") else load()
    msets = {}
    for d in DS:
        f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib"); pre = f"{d}.MetaCell"
        msets[d] = {p: set(r["cluster_ids"][pre]) for p, r in f["pseudobulk_records"].items()}
    chosen = {}
    for d in DS:
        info, _ = data[d]
        for k in sorted(set(info.cls)):
            c_ids = list(info.index[(info.cls == k) & info.ctrl]); s_ids = list(info.index[(info.cls == k) & ~info.ctrl])
            if len(c_ids) < 5 or len(s_ids) < 3: continue
            ci, si = independent_set(msets[d], c_ids), independent_set(msets[d], s_ids)
            if len(ci) >= 5 and len(si) >= 3: chosen[(d, k)] = (ci, si)
    rows = []
    for space in ["input", "e"]:
        panels = {d: [] for d in DS}
        for (d, k), (ci, si) in chosen.items():
            info, Zs = data[d]; Z = Zs[space]; rng = np.random.default_rng(0)
            C, S = Z[info.index.get_indexer(ci)], Z[info.index.get_indexer(si)]
            X, y = np.r_[C, S], np.r_[np.zeros(len(C)), np.ones(len(S))]
            e, p = etest(X, y, rng); auc = augur_auc(C, S, rng); asw = float(silhouette_score(X, y))
            dc, ds = dist_to_ctrl(C, S)
            panels[d].append((k, dc, ds, e, p, auc, asw))
            rows.append(dict(space=space, dataset=d, cls=k, n_ctrl=len(ci), n_stim=len(si), n_ctrl_all=int(((info.cls == k) & info.ctrl).sum()),
                             n_stim_all=int(((info.cls == k) & ~info.ctrl).sum()), edist=e, etest_p=p, augur_auc=auc, asw=asw))
            print(space, d, k, f"E {e:.3f} p {p:.3f} AUC {auc:.2f} ASW {asw:.2f}", flush=True)
        ncol = max(len(v) for v in panels.values())
        fig, axs = plt.subplots(len(DS), ncol, figsize=(2.3 * ncol, 2.25 * len(DS)), squeeze=False)
        for ax in axs.ravel(): ax.axis("off")
        for i, d in enumerate(DS):
            for j, (k, dc, ds, e, p, auc, asw) in enumerate(panels[d]):
                ax = axs[i, j]; ax.axis("on")
                xmax = max(dc.max(), ds.max()) * 1.08; bins = np.linspace(0, xmax, 16)
                ax.hist(dc, bins=bins, density=True, color="#9B9A97", alpha=0.5, lw=0)
                ax.hist(ds, bins=bins, density=True, color=COLD[d], alpha=0.55, lw=0)
                ax.text(0.97, 0.95, f"E {e:.2f}, " + (f"p {p:.3f}" if p >= 0.002 else "p <0.002") + f"\nAugur AUC {auc:.2f}\nASW {asw:.2f}",
                        transform=ax.transAxes, ha="right", va="top", fontsize=7, color=TXT, fontweight="bold" if p < 0.01 else "normal",
                        bbox=dict(facecolor="#191919", alpha=0.7, edgecolor="none", pad=2))
                ax.set_title(f"{k} (n {len(dc)}/{len(ds)})", fontsize=8, pad=3)
                ax.set_xlim(0, xmax); ax.set_yticks([]); ax.tick_params(labelsize=6.5)
                for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
                if j == 0: ax.set_ylabel(LAB[d], color=COLD[d], fontweight="bold", fontsize=11)
            axs[i, 0].set_xlabel("distance to control centre", fontsize=7)
        h = [plt.Line2D([], [], color="#9B9A97", lw=7, alpha=0.6, label="control pseudobulks (metacell-disjoint): distance to the centre of the other controls"),
             plt.Line2D([], [], color=TXT, lw=7, alpha=0.6, label="stimulated pseudobulks (metacell-disjoint): distance to the control centre (dataset colour)"),
             plt.Line2D([], [], ls="", label="E = E-distance between the two clouds (scPerturb), p = E-test (label permutation); bold p < 0.01"),
             plt.Line2D([], [], ls="", label="Augur AUC = random-forest CV AUC stimulated vs control on balanced subsamples (0.5 = indistinguishable); ASW = silhouette of the labelling (0 = mixed)")]
        fig.legend(handles=h, loc="lower center", ncol=1, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.06), handlelength=1.5)
        nm = {"input": "input embedding (30-d PMultiVI)", "e": "Bolero e (cell encoder output, 512-d)"}[space]
        fig.suptitle(f"Are stimulated pseudobulks somewhere else than controls? {nm}; metacell-disjoint pseudobulks only\n"
                     "histograms: distance to the control centre (for the eye); numbers: E-distance / E-test, Augur AUC, silhouette, all in the full space", fontsize=10, y=1.0)
        fig.tight_layout(h_pad=1.3)
        [fig.savefig(f"{OUT}/ctrl_vs_stim_sep_{space}.{ext}", dpi=160, bbox_inches="tight") for ext in ("png", "svg")]
        plt.close(fig)
    t = pd.DataFrame(rows); t.to_csv(f"{OUT}/ctrl_vs_stim_sep.tsv", sep="\t", index=False, float_format="%.3f")
    t["sig"] = t.etest_p < 0.01
    print(t.groupby(["space", "dataset"]).agg(n_types=("cls", "size"), edist=("edist", "median"), n_sig=("sig", "sum"),
                                              augur_auc=("augur_auc", "median"), asw=("asw", "median"), n_ctrl=("n_ctrl", "sum"), n_stim=("n_stim", "sum")).round(2).to_string())
    print("done", flush=True)


if __name__ == "__main__":
    main()
