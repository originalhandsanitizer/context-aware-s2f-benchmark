"""The benchmark on both held-out folds, averaged. Fold 3 is the test fold of Scooby and of the retrained Bolero and the
validation fold of the AlphaGenome 2 fold-1 model; fold 4 is the other way round. Scoring every model on both folds
and averaging gives each model one test fold and one validation fold.

Per fold everything is as in ag2_bench/compare_ag2.py (same loaders, truths, normalisation, metrics): fold 3 from the
existing predictions, fold 4 from fold4/preds and fold4/ag2/preds (sets: fold4/prep_fold4.py). A score is computed
inside each fold and the two are averaged; features are never pooled across folds for a correlation. The interval is a
paired bootstrap (300 resamples of the features inside each fold) of the averaged difference to Scooby.
"strict" = the same without features inside a 1 Mb AG fold-1 training window.
Figures pool the points of the two folds; the r printed in a panel is the mean of the two folds' r.
  avg_*      panels of the blog: Scooby, ablation, DNA-only mode, signal-aware mode, Bolero-10M, dataset average
  avg_ag2_*  Scooby, DNA-only mode, signal-aware mode, AlphaGenome 2 (two arms), dataset average
usage: $SPY fold4/compare_folds.py -> fold4/results/avg_{atac,rna}.tsv, fold4/figures/avg{,_ag2}_{atac,rna}_{a,b}.{png,pdf,jpg}
The scores (with bootstrap) and the plotted values are kept in fold4/cache/scores_{atac,rna}.pkl, so changing a title, colour or
panel list (models(), TITLES, BLOG, WITH_AG2) and running again only redraws. RESCORE=1 $SPY fold4/compare_folds.py scores again.
CORR=spearman $SPY fold4/compare_folds.py: the same figures and table with Spearman instead of Pearson correlation, computed from the
cached values (no bootstrap interval) -> results/avg_{atac,rna}_spearman.tsv, figures/avg{,_ag2}_{atac,rna}_spearman_{a,b}.
"""
import os, glob, importlib.util, numpy as np, pandas as pd
B = "__BENCH_ROOT__"; F = f"{B}/fold4"; P4 = f"{F}/preds"


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


ca = mod("ca", f"{B}/ag2_bench/compare_ag2.py"); cf, s2, sc, sf, rc = ca.cf, ca.s2, ca.sc, ca.sf, ca.rc
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
N_10M = "Bolero-10M (published, with reference signal;\nfolds 3 and 4 SEEN in its training)"
AG2 = [a for a, _, _ in ca.ARMS if a.endswith("FOLD_1")]
BLOG = ["scooby", "ablation", "dna_only", "signal_aware", "b10m", "average"]                     # panels of the blog
WITH_AG2 = ["scooby", "dna_only", "signal_aware"] + AG2 + ["average"]                            # panels of the AlphaGenome 2 figure
SPEARMAN = os.environ.get("CORR", "pearson").lower() == "spearman"
TITLES = {"atac": ("peaks", "(a) Across-peak comparison, ATAC, NeurIPS BMMC, Scooby's held-out peaks, folds 3 and 4",
                   "(b) Between-cell-type deviations (minus cell-type mean, minus peak mean), ATAC, same peaks"),
          "rna": ("genes", "(a) Across-gene comparison, RNA, NeurIPS BMMC, held-out genes, folds 3 and 4" + ca.TT,
                  "(b) Between-cell-type deviations (minus cell-type mean, minus gene mean), RNA, same genes" + ca.TT)}


def models(kind):
    """key -> (panel title, colour, ...): ca.models with Bolero-10M's title for two folds. Change titles and colours there or here; a rerun only redraws."""
    d = ca.models(kind); d["b10m"] = (N_10M,) + d["b10m"][1:]; return d


def ag2(root, CT, PK, G, fold):
    """AG2 predictions of one fold; reading ~28,000 small files per arm is slow, so the assembled matrices are cached
    (fold4/cache, keyed by the number of saved calls) and the tracks used are written when they are read"""
    ca.A = root; out = []; os.makedirs(f"{F}/cache", exist_ok=True)
    for a in AG2:
        nf = len(glob.glob(f"{root}/preds/{a}/*/w*.npz")); f = f"{F}/cache/ag2_fold{fold}_{a}_{nf}.npz"
        if not os.path.exists(f):
            k = len(ca.USED); Pa, Pg = ca.load_ag2(a, CT, PK, G); np.savez_compressed(f, Pa=Pa, Pg=Pg)
            pd.DataFrame(ca.USED[k:]).drop_duplicates(["arm", "output", "strand", "tracks"]).to_csv(f"{F}/results/ag2_tracks_used_fold{fold}_{a}.tsv", sep="\t", index=False)
        z = np.load(f); out.append((a, z["Pa"], z["Pg"])); print(f"AG2 {a} fold {fold}: {nf} saved calls", flush=True)
    return out


def gene_strict(root, G):
    ga = pd.read_csv(f"{root}/gene_assign.tsv", sep="\t").drop_duplicates("gene_id").set_index("gene_id").reindex(G.gene_id.values)
    out = np.zeros(len(G), bool); ok = ga.gStart.notna().values
    out[ok] = s2.ag_train_window(ga.Chromosome.values[ok].astype(str), ga.gStart.values[ok].astype(int), ga.gEnd.values[ok].astype(int)); return out


def b10m_gene(pattern, CT, G):
    fs = sorted(glob.glob(pattern))
    if not fs: return np.full((len(G), len(CT)), np.nan)
    q = [np.load(f, allow_pickle=True) for f in fs]; ctb = q[0]["celltype"]; assert all((x["celltype"] == ctb).all() for x in q)
    gid = np.concatenate([x["gene_id"] for x in q]); pb = np.concatenate([x["pred"] for x in q])
    return pd.DataFrame(np.stack([pb[:, ctb == c].mean(1) for c in CT], 1), index=gid).reindex(G.gene_id).values


def fold3():
    CT, rna, atac = sc.load(); PK, G = atac["feat"], rna["feat"]; n, R, GD = len(PK), cf.R, cf.GD; a2 = ag2(f"{B}/ag2_bench", CT, PK, G, 3)
    A = [("scooby", atac["scooby"]), ("ablation", sf.load_retrained(f"{R}/preds/nosignal-clean-rep0-e20-none_*.npz", CT, n)),
         ("dna_only", sf.load_retrained(f"{R}/preds/signal-clean-rep0-e20-none_*.npz", CT, n)), ("signal_aware", sf.load_retrained(f"{R}/preds/signal-clean-rep0-e20-refp0_*.npz", CT, n)),
         ("b10m", sf.load_retrained(f"{R}/preds/b10m_bin_*.npz", CT, n))] + [(a, Pa) for a, Pa, _ in a2] + [("average", atac["reference"])]
    T = atac["T"]; atac_ = (A, T, (PK.set == "S").values & np.isfinite(T).all(1), s2.ag_train_window(PK.Chromosome.values, PK.Start.values, PK.End.values))
    n = len(G); T = rc.bolero_truth(CT, G)
    M = [("scooby", rc.load_scooby_genes(f"{B}/scooby_wholegene/preds/genes_*.npz", CT, n)), ("ablation", rc.load_gene(f"{GD}/preds/nosignal-e20-none_*.npz", CT, n)),
         ("dna_only", rc.load_gene(f"{GD}/preds/signal-e20-none_*.npz", CT, n)), ("signal_aware", rc.load_gene(f"{GD}/preds/signal-e20-ref_*.npz", CT, n)),
         ("b10m", rna["Bolero"])] + [(a, Pg) for a, _, Pg in a2] + [("average", rna["reference"])]
    rna_ = (M, T, (G.set == "S").values & (G.bolero_fold.astype(str) == "3").values & np.isfinite(T).all(1), gene_strict(f"{B}/ag2_bench", G))
    return CT, atac_, rna_


def fold4(CT):
    S = f"{F}/sets"; PK = pd.read_csv(f"{S}/peaks.tsv", sep="\t"); G = pd.read_pickle(f"{S}/genes.pkl"); n = len(PK); a2 = ag2(f"{F}/ag2", CT, PK, G, 4)
    rep = lambda v: np.repeat(np.load(v)[:, None], len(CT), 1)
    A = [("scooby", sf.load_scooby_like(f"{P4}/scooby_tiles_*.npz", CT, n)), ("ablation", sf.load_retrained(f"{P4}/atac-nosignal-none_*.npz", CT, n)),
         ("dna_only", sf.load_retrained(f"{P4}/atac-signal-none_*.npz", CT, n)), ("signal_aware", sf.load_retrained(f"{P4}/atac-signal-refp0_*.npz", CT, n)),
         ("b10m", sf.load_retrained(f"{P4}/b10m_bin_*.npz", CT, n))] + [(a, Pa) for a, Pa, _ in a2] + [("average", rep(f"{S}/atac_reference.npy"))]
    T = np.load(f"{S}/atac_truth.npy"); atac_ = (A, T, (PK.set == "S").values & np.isfinite(T).all(1), s2.ag_train_window(PK.Chromosome.values, PK.Start.values, PK.End.values))
    n = len(G); T = rc.bolero_truth(CT, G)
    M = [("scooby", rc.load_scooby_genes(f"{P4}/scooby_wg_*.npz", CT, n)), ("ablation", rc.load_gene(f"{P4}/gene-nosignal-none_*.npz", CT, n)),
         ("dna_only", rc.load_gene(f"{P4}/gene-signal-none_*.npz", CT, n)), ("signal_aware", rc.load_gene(f"{P4}/gene-signal-ref_*.npz", CT, n)),
         ("b10m", b10m_gene(f"{P4}/b10m_gene_*.npz", CT, G))] + [(a, Pg) for a, _, Pg in a2] + [("average", rep(f"{S}/rna_reference.npy"))]
    rna_ = (M, T, (G.set == "S").values & (G.bolero_fold.astype(str) == "4").values & np.isfinite(T).all(1), gene_strict(f"{F}/ag2", G))
    return atac_, rna_


def score_fold(M, T, mask, strict, fold, unit, keep):
    M = [x for x in M if x[0] in keep]; n0 = int(mask.sum())
    for _, P in M: mask = mask & np.isfinite(P).all(1)
    idx = np.where(mask)[0]; st = idx[~strict[idx]]
    print(f"fold {fold}: {len(idx)} {unit} scored ({n0 - len(idx)} dropped: no prediction from some model), {len(st)} outside AG training windows", flush=True)
    rng = np.random.default_rng(0); boots = [rng.choice(idx, len(idx), replace=True) for _ in range(300)]; out = {}
    for nm, P in M:
        r = sc.metrics(P[idx], T[idx]); rs = sc.metrics(P[st], T[st]); bm = [sc.metrics(P[b], T[b]) for b in boots]
        out[nm] = dict(lp=r["lp"].astype(np.float32), lt=r["lt"].astype(np.float32), dp=r["dp"].astype(np.float32), dt=r["dt"].astype(np.float32), across=r["across_mean"], dev=r["dev_r"], across_strict=rs["across_mean"], dev_strict=rs["dev_r"],
                       ba=np.array([x["across_mean"] for x in bm]), bd=np.array([x["dev_r"] for x in bm]))
    return out, len(idx), len(st)


def table(r3, r4, n3, n4, base, tag, S):
    ci = lambda d: f"[{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]"; rows = []
    for nm in r3:
        a, b = r3[nm], r4[nm]; row = dict(model=S[nm][0].replace("\n", " "), key=nm)
        for k, lab in (("across", "across_r"), ("dev", "deviation_r")):
            row.update({f"{lab}_mean": (a[k] + b[k]) / 2, f"{lab}_fold3": a[k], f"{lab}_fold4": b[k]})
        if nm != base:
            row["d_across_vs_Scooby_CI"] = ci(((a["ba"] - r3[base]["ba"]) + (b["ba"] - r4[base]["ba"])) / 2)
            row["d_dev_vs_Scooby_CI"] = ci(((a["bd"] - r3[base]["bd"]) + (b["bd"] - r4[base]["bd"])) / 2)
        row.update(across_r_strict_mean=(a["across_strict"] + b["across_strict"]) / 2, deviation_r_strict_mean=(a["dev_strict"] + b["dev_strict"]) / 2)
        rows.append(row)
    t = pd.DataFrame(rows); t["n_fold3"], t["n_fold4"], t["n_strict_fold3"], t["n_strict_fold4"] = n3[0], n4[0], n3[1], n4[1]
    t.to_csv(f"{F}/results/{tag}.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 300, "display.max_colwidth", 60): print(t.drop(columns=[c for c in t if "strict" in c or c.startswith("n_") or c == "key"]).round(4).to_string(index=False), flush=True)
    return t


def draw(r3, r4, names, S, unit, tag, ta, tb, n3, n4, corr="Pearson"):
    names = [n for n in names if n in r3]; cat = lambda nm, k: np.concatenate([r3[nm][k].ravel(), r4[nm][k].ravel()])
    box = dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#CCCCCC")
    for kind, use, ttl in (("a", names, ta), ("b", names[:-1], tb)):                     # the dataset average has no deviations
        kx, ky = ("lp", "lt") if kind == "a" else ("dp", "dt")
        hi = max(max(np.abs(cat(nm, kx)).max(), np.abs(cat(nm, ky)).max()) for nm in use) * (1.02 if kind == "a" else 1.03); lo = 0 if kind == "a" else -hi
        fig, axs = plt.subplots(1, len(use), figsize=(5.2 * len(use), 5.4))
        for ax, nm in zip(axs, use):
            hb = ax.hexbin(cat(nm, kx), cat(nm, ky), gridsize=60, mincnt=1, cmap=cf.cmap_for(S[nm][1]), norm=LogNorm(), linewidths=0, rasterized=True, extent=(lo, hi, lo, hi))
            ax.plot([lo, hi], [lo, hi], color="#888888", lw=0.7, ls="--"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal"); ax.set_title(S[nm][0])
            k = "across" if kind == "a" else "dev"; a, b = r3[nm][k], r4[nm][k]
            if kind == "a":
                ax.set_xlabel("Predicted, log2(CPM+1)"); ax.set_ylabel("Observed, log2(CPM+1)"); head = "mean per-cell-type R" if corr == "Pearson" else f"mean {corr} R"
            else:
                for v in (-1, 1): ax.axvline(v, color=cf.GRID, lw=0.6); ax.axhline(v, color=cf.GRID, lw=0.6)
                ax.set_xlabel("Predicted deviation"); ax.set_ylabel("Observed deviation"); head = f"{corr} R"
            ax.text(0.03, 0.97, f"{head} = {(a + b) / 2:.2f}\nfold 3: {a:.2f}, {n3:,} {unit}\nfold 4: {b:.2f}, {n4:,} {unit}", transform=ax.transAxes, va="top", fontsize=9, bbox=box)
            cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("points per hexagon (log scale)")
            for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        fig.suptitle(ttl, y=1.02); fig.tight_layout()
        [fig.savefig(f"{F}/figures/{tag}_{kind}.{e}", dpi=250, bbox_inches="tight", **({"pil_kwargs": {"quality": 95}} if e == "jpg" else {})) for e in ("png", "pdf", "jpg")]; plt.close(fig)


def score_all():
    CT, a3, g3 = fold3(); a4, g4 = fold4(CT)
    for mname, x3, x4 in (("atac", a3, a4), ("rna", g3, g4)):
        unit = TITLES[mname][0]; cov = lambda x: {k for k, P in x[0] if np.isfinite(P[x[2]]).all(1).mean() >= 0.98}
        keep = cov(x3) & cov(x4); skip = [k for k, _ in x3[0] if k not in keep]
        if skip: print("NOT SCORED (predictions incomplete in a fold):", skip, flush=True)
        print(f"\n{mname}", flush=True)
        r3, n3, s3 = score_fold(*x3, 3, unit, keep); r4, n4, s4 = score_fold(*x4, 4, unit, keep)
        pd.to_pickle(dict(r3=r3, r4=r4, n3=(n3, s3), n4=(n4, s4)), f"{F}/cache/scores_{mname}.pkl")


def spearman(mname, r3, r4):
    """Spearman scores of each fold from the cached values (ranks are the same before and after the log): the mean of the per-cell-type
    Spearman r, and the Spearman r of the deviations. Kept in cache/spearman_<mname>.pkl; recomputed when the scores are newer."""
    f, src = f"{F}/cache/spearman_{mname}.pkl", f"{F}/cache/scores_{mname}.pkl"
    if os.path.exists(f) and os.path.getmtime(f) >= os.path.getmtime(src): return pd.read_pickle(f)
    from scipy.stats import spearmanr
    one = lambda d: dict(across=float(np.mean([spearmanr(d["lp"][:, j], d["lt"][:, j])[0] for j in range(d["lp"].shape[1])])),
                         dev=float(spearmanr(d["dp"].ravel(), d["dt"].ravel())[0]) if np.ptp(d["dp"]) > 1e-6 else np.nan)
    out = {3: {nm: one(d) for nm, d in r3.items()}, 4: {nm: one(d) for nm, d in r4.items()}}; pd.to_pickle(out, f); return out


def render_spearman(mname):
    z = pd.read_pickle(f"{F}/cache/scores_{mname}.pkl"); r3, r4, n3, n4 = z["r3"], z["r4"], z["n3"], z["n4"]; S = models(mname); unit, ta, tb = TITLES[mname]
    sp = spearman(mname, r3, r4); r3 = {nm: {**r3[nm], **sp[3][nm]} for nm in r3}; r4 = {nm: {**r4[nm], **sp[4][nm]} for nm in r4}
    t = pd.DataFrame([dict(model=S[nm][0].replace("\n", " "), key=nm, across_spearman_mean=(r3[nm]["across"] + r4[nm]["across"]) / 2, across_spearman_fold3=r3[nm]["across"],
                           across_spearman_fold4=r4[nm]["across"], deviation_spearman_mean=(r3[nm]["dev"] + r4[nm]["dev"]) / 2, deviation_spearman_fold3=r3[nm]["dev"],
                           deviation_spearman_fold4=r4[nm]["dev"], n_fold3=n3[0], n_fold4=n4[0]) for nm in r3])
    t.to_csv(f"{F}/results/avg_{mname}_spearman.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 300, "display.max_colwidth", 60): print(f"\n{mname}, Spearman\n" + t.drop(columns=["key", "n_fold3", "n_fold4"]).round(4).to_string(index=False), flush=True)
    draw(r3, r4, BLOG, S, unit, f"avg_{mname}_spearman", ta, tb, n3[0], n4[0], "Spearman")
    if any(a in r3 for a in AG2): draw(r3, r4, WITH_AG2, S, unit, f"avg_ag2_{mname}_spearman", ta + ca.HO, tb + ca.HO, n3[0], n4[0], "Spearman")


def render(mname):
    """tables and figures from the cached scores; no scoring is repeated"""
    z = pd.read_pickle(f"{F}/cache/scores_{mname}.pkl"); r3, r4, n3, n4 = z["r3"], z["r4"], z["n3"], z["n4"]; S = models(mname); unit, ta, tb = TITLES[mname]
    print(f"\n{mname}: fold 3 {n3[0]} {unit}, fold 4 {n4[0]} {unit}", flush=True)
    table(r3, r4, n3, n4, "scooby", f"avg_{mname}", S)
    draw(r3, r4, BLOG, S, unit, f"avg_{mname}", ta, tb, n3[0], n4[0])
    if any(a in r3 for a in AG2): draw(r3, r4, WITH_AG2, S, unit, f"avg_ag2_{mname}", ta + ca.HO, tb + ca.HO, n3[0], n4[0])


def main():
    [os.makedirs(f"{F}/{d}", exist_ok=True) for d in ("results", "figures", "cache")]
    if os.environ.get("RESCORE") or not all(os.path.exists(f"{F}/cache/scores_{m}.pkl") for m in TITLES): score_all()
    for m in TITLES: (render_spearman if SPEARMAN else render)(m)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
