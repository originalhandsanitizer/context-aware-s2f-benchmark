"""Presentation figures, Scooby vs Bolero, with the extra panel "Bolero trained with reference, run without it".
Panels: Scooby (published), Bolero retrained without reference (ablation, nosignal_prob 1.0), Bolero retrained with reference (Bolero default
nosignal_prob 0.2) run WITHOUT it, the same model run with it, Bolero-10M, dataset average (panel (a) only). No Scooby-2.
  ATAC: Scooby's fold-3 S peaks (bmmc_fold3/preds)
  RNA, Bolero's truth (whole-gene 10x counts): Scooby read out over the whole gene (run_scooby_wholegene.py)
  RNA, Scooby's truth (exon coverage in its 196 kb window): Scooby's own exon readout
Metrics as scooby_bench/score.py; paired bootstrap (300) 95% CI of the difference to Scooby.
usage: compare_final.py -> results/final_{atac,rna,rna-bolero_truth}.tsv, figures/final_{...}_{a,b}.{png,pdf,jpg}
"""
import os, importlib.util, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap, to_rgb
B = "__BENCH_ROOT__"; R = f"{B}/bmmc_fold3"; GD = f"{R}/gene"; W = f"{B}/scooby_wholegene"


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


sc = mod("sc", f"{B}/scooby_bench/score.py"); sf = mod("sf", f"{R}/score_fold3.py"); rc = mod("rc", f"{GD}/rna_compare.py")
INK, GRID = "#222222", "#B8B8B8"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#555555", "font.size": 10,
                     "axes.titlesize": 10, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.transparent": False})
cmap_for = lambda c: LinearSegmentedColormap.from_list("m", [1 - (1 - np.array(to_rgb(c))) * 0.18, np.array(to_rgb(c)), np.array(to_rgb(c)) * 0.45])
# naming follows the Bolero paper: "DNA-only mode" = model trained with the reference signal (withheld on 20% of steps)
# run without it; "signal-aware mode" = same model run with it. The never-saw-reference model is our ablation, not Bolero's DNA-only.
N_DNA = "Bolero retrained without reference signal\n(ablation: never sees it, in training or at test)"
N_REF_OFF = "Bolero retrained, DNA-only mode\n(trained with reference signal, run without it)"
N_REF = "Bolero retrained, signal-aware mode\n(run with reference signal)"
N_10M = "Bolero-10M (published, with reference signal;\nfold 3 SEEN in its training)"
C_DNA, C_REF_OFF, C_REF, C_10M, C_AVG = "#15918A", "#7FA0D8", "#3566B0", "#7A4FB8", "#6E6E6E"


def score_table(M, T, idx, base):
    rng = np.random.default_rng(0); boots = [rng.choice(idx, len(idx), replace=True) for _ in range(300)]
    P0 = dict((nm, P) for nm, _, P, _ in M)[base]
    b0 = [sc.metrics(P0[b], T[b]) for b in boots]; rows = []
    for nm, _, P, _ in M:
        r = sc.metrics(P[idx], T[idx]); row = dict(model=nm.replace("\n", " "), across_r=r["across_mean"], deviation_r=r["dev_r"])
        if nm != base:
            bm = [sc.metrics(P[b], T[b]) for b in boots]
            da = np.array([x["across_mean"] - y["across_mean"] for x, y in zip(bm, b0)]); dd = np.array([x["dev_r"] - y["dev_r"] for x, y in zip(bm, b0)])
            row.update({"d_across_vs_Scooby_CI": f"[{np.percentile(da, 2.5):+.4f}, {np.percentile(da, 97.5):+.4f}]",
                        "d_dev_vs_Scooby_CI": f"[{np.percentile(dd, 2.5):+.4f}, {np.percentile(dd, 97.5):+.4f}]"})
        rows.append(row)
    t = pd.DataFrame(rows); t["n_features"] = len(idx); return t


def draw(M, T, idx, unit, tag, title_a, title_b):
    res = [(nm, c, sc.metrics(P[idx], T[idx]), f) for nm, c, P, f in M]
    A = [x for x in res if x[3]]; Bd = [x for x in res if x[3] is True]
    hi = max(max(r["lp"].max(), r["lt"].max()) for _, _, r, _ in A) * 1.02
    fig, axs = plt.subplots(1, len(A), figsize=(5.2 * len(A), 5.4))
    for ax, (nm, c, r, _) in zip(axs, A):
        hb = ax.hexbin(r["lp"].ravel(), r["lt"].ravel(), gridsize=60, mincnt=1, cmap=cmap_for(c), norm=LogNorm(), linewidths=0, rasterized=True, extent=(0, hi, 0, hi))
        ax.plot([0, hi], [0, hi], color="#888888", lw=0.7, ls="--"); ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.set_title(nm); ax.set_xlabel("Predicted, log2(CPM+1)"); ax.set_ylabel("Observed, log2(CPM+1)")
        ax.text(0.03, 0.97, f"mean per-cell-type R = {r['across_mean']:.2f}\n{len(idx):,} {unit} x {T.shape[1]} cell types", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"))
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("points per hexagon (log scale)")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.suptitle(title_a, y=1.02); fig.tight_layout()
    [fig.savefig(f"{W}/figures/final_{tag}_a.{e}", dpi=170, bbox_inches="tight") for e in ("png", "pdf", "jpg")]; plt.close(fig)
    q = max(max(np.abs(r["dp"]).max(), np.abs(r["dt"]).max()) for _, _, r, _ in Bd) * 1.03
    fig, axs = plt.subplots(1, len(Bd), figsize=(5.2 * len(Bd), 5.4))
    for ax, (nm, c, r, _) in zip(axs, Bd):
        hb = ax.hexbin(r["dp"].ravel(), r["dt"].ravel(), gridsize=60, mincnt=1, cmap=cmap_for(c), norm=LogNorm(), linewidths=0, rasterized=True, extent=(-q, q, -q, q))
        ax.plot([-q, q], [-q, q], color="#888888", lw=0.7, ls="--")
        for v in (-1, 1): ax.axvline(v, color=GRID, lw=0.6); ax.axhline(v, color=GRID, lw=0.6)
        ax.set_xlim(-q, q); ax.set_ylim(-q, q); ax.set_aspect("equal"); ax.set_title(nm); ax.set_xlabel("Predicted deviation"); ax.set_ylabel("Observed deviation")
        ax.text(0.03, 0.97, f"Pearson R = {r['dev_r']:.2f}\nn = {r['dp'].size:,}", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"))
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03); cb.set_label("points per hexagon (log scale)")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.suptitle(title_b, y=1.02); fig.tight_layout()
    [fig.savefig(f"{W}/figures/final_{tag}_b.{e}", dpi=170, bbox_inches="tight") for e in ("png", "pdf", "jpg")]; plt.close(fig)


def run(M, T, mask, unit, tag, title_a, title_b):
    for _, _, P, _ in M: mask &= np.isfinite(P).all(1)
    idx = np.where(mask)[0]; print(tag, unit, len(idx), flush=True)
    t = score_table(M, T, idx, M[0][0]); t.to_csv(f"{W}/results/final_{tag}.tsv", sep="\t", index=False); print(t.round(4).to_string(index=False), flush=True)
    draw(M, T, idx, unit, tag, title_a, title_b)


def main():
    CT, rna, atac = sc.load()
    PK, T = atac["feat"], atac["T"]; n = len(PK)
    M = [("Scooby (published)", "#D9822B", atac["scooby"], True),
         (N_DNA, C_DNA, sf.load_retrained(f"{R}/preds/nosignal-clean-rep0-e20-none_*.npz", CT, n), True),
         (N_REF_OFF, C_REF_OFF, sf.load_retrained(f"{R}/preds/signal-clean-rep0-e20-none_*.npz", CT, n), True),
         (N_REF, C_REF, sf.load_retrained(f"{R}/preds/signal-clean-rep0-e20-ref_*.npz", CT, n), True),
         (N_10M, C_10M, sf.load_retrained(f"{R}/preds/b10m_bin_*.npz", CT, n), True),
         ("Dataset-average accessibility\n(no model; same for every cell type)", C_AVG, atac["reference"], "a")]
    run(M, T, (PK.set == "S").values & np.isfinite(T).all(1), "peaks", "atac",
        "(a) Across-peak comparison, ATAC, NeurIPS BMMC, Scooby's held-out peaks (fold 3)",
        "(b) Between-cell-type deviations (minus cell-type mean, minus peak mean), ATAC, same peaks")
    G = rna["feat"]; n = len(G)
    WG = rc.load_scooby_genes(f"{W}/preds/genes_*.npz", CT, n)
    bol = [(N_DNA, C_DNA, rc.load_gene(f"{GD}/preds/nosignal-e20-none_*.npz", CT, n), True),
           (N_REF_OFF, C_REF_OFF, rc.load_gene(f"{GD}/preds/signal-e20-none_*.npz", CT, n), True),
           (N_REF, C_REF, rc.load_gene(f"{GD}/preds/signal-e20-ref_*.npz", CT, n), True),
           (N_10M, C_10M, rna["Bolero"], True),
           ("Dataset-average expression\n(no model; same for every cell type)", C_AVG, rna["reference"], "a")]
    for BT in (True, False):
        T = rc.bolero_truth(CT, G) if BT else rna["T"]
        M = [("Scooby (published), whole-gene readout" if BT else "Scooby (published)", "#D9822B", WG if BT else rna["scooby"], True)] + bol
        tt = ("; ground truth = whole-gene 10x counts (Bolero's definition); Scooby read out over the whole gene" if BT
              else "; ground truth = Scooby's definition (exon coverage in its 196 kb window)")
        run(M, T, (G.set == "S").values & (G.bolero_fold.astype(str) == "3").values & np.isfinite(T).all(1), "genes",
            "rna-bolero_truth" if BT else "rna",
            "(a) Across-gene comparison, RNA, NeurIPS BMMC, held-out fold-3 genes" + tt,
            "(b) Between-cell-type deviations (minus cell-type mean, minus gene mean), RNA, same genes" + tt)
    print("saved")


if __name__ == "__main__":
    main()
