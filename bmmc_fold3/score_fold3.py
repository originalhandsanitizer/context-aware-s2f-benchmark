"""BMMC ATAC comparison on two test sets, every model on the same peaks, same truth, same cell types (21):
  S = Scooby's held-out peaks (fold 3): unseen by Scooby, by both backbones (Borzoi / Flashzoi hold out folds 3-4),
      and by the retrained single-dataset Bolero (bmmc_fold3 runs); SEEN by the published Bolero-10M
  B = Bolero's held-out peaks (fold 1): unseen by the published Bolero-10M fine-tuning, but SEEN by Scooby and by both
      backbones' pre-training (Bolero's tutorial wrongly treats Flashzoi replicate 0 as a fold-0 CV model)
Bolero pseudobulks under the unified standard: label-pure (100% of cells carry the label) and metacell-disjoint
(largest independent set per cell type); per cell type = mean prediction over those. The retrained runs use the
clean records, which are pure and disjoint by construction.
Metrics as scooby_bench/score.py: per-cell-type columns scaled to 1e6 over the scored peaks, log2(x+1);
across-peak Pearson per cell type (mean over 21) and the between-cell-type deviation r.

usage: score_fold3.py [name=glob ...]   e.g.  "Bolero-10M (published, DNA-only)=preds/b10m_none_*.npz"
"""
import sys, os, glob, importlib.util, joblib, numpy as np, pandas as pd
CWD = os.getcwd()                                  # imported modules change the working directory
B = "__BENCH_ROOT__"
spec = importlib.util.spec_from_file_location("sc", f"{B}/scooby_bench/score.py"); sc = importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
sys.path.insert(0, f"{B}/state_viz")
from ctrl_vs_stim_sep import independent_set


def disjoint_pure_names():
    f = joblib.load(f"{B}/bmmc_fold3/records_author.cov5000000.joblib")
    sets = {p: set(r["cluster_ids"]["NeurIPSBMMC.MetaCell"]) for p, r in f["pseudobulk_records"].items()}
    sub = f["pseudobulk_annot"]["subclass"]
    keep = []
    for s, ids in sub[sub.index.isin(list(sc.PURE))].groupby(sub[sub.index.isin(list(sc.PURE))]):
        keep += independent_set(sets, list(ids.index))
    return set(keep)


def load_published_bolero(CT, n_peaks, names_ok):
    P = np.full((n_peaks, len(CT)), np.nan)
    for k in range(10):
        parts = [np.load(f, allow_pickle=True) for f in (f"{sc.OUT}/bolero_atac_{k}.npz", f"{sc.OUT}/bolero_atac2_{k}.npz") if os.path.exists(f)]
        if not parts: continue
        nm = np.concatenate([q["names"] for q in parts]); keep = np.isin(nm, list(names_ok))
        pr_ = np.concatenate([q["pred_bin"] for q in parts], 0)[keep]; cts = np.concatenate([q["celltype"] for q in parts])[keep]
        P[parts[0]["peak_id"]] = np.stack([pr_[cts == c].mean(0) for c in CT], 1)
    return P


def load_retrained(pattern, CT, n_peaks):
    P = np.full((n_peaks, len(CT)), np.nan)
    for f in sorted(glob.glob(pattern if os.path.isabs(pattern) else os.path.join(CWD, pattern))):
        q = np.load(f, allow_pickle=True)
        P[q["peak_id"]] = np.stack([q["pred_bin"][q["celltype"] == c].mean(0) for c in CT], 1)
    return P


def load_scooby_like(pattern, CT, n_peaks):
    """npz in run_scooby's tiles format (pid, pred peaks x celltypes, celltypes), e.g. scooby_ref/infer.py outputs"""
    P = np.full((n_peaks, len(CT)), np.nan)
    for f in sorted(glob.glob(pattern if os.path.isabs(pattern) else os.path.join(CWD, pattern))):
        q = np.load(f, allow_pickle=True); order = [list(q["celltypes"]).index(c) for c in CT]
        P[q["pid"]] = q["pred"][:, order]
    return P


def main():
    CT, rna, atac = sc.load()
    PK, T = atac["feat"], atac["T"]
    ok = disjoint_pure_names()
    models = {"Scooby (published)": atac["scooby"]}
    if os.environ.get("OLD_B10M"):
        models["Bolero-10M (published, old run: analysisSet fasta, ref signal)"] = load_published_bolero(CT, len(PK), ok)
    for arg in sys.argv[1:]:
        name, pat = arg.split("=", 1)
        models[name] = load_scooby_like(pat[7:], CT, len(PK)) if pat.startswith("scooby:") else load_retrained(pat, CT, len(PK))
    def seen(s, name):
        if s == "S":
            return "SEEN in fine-tuning" if "Bolero-10M" in name else "unseen"
        if "Scooby" in name: return "SEEN in fine-tuning + backbone"
        if "Bolero-10M" in name: return "SEEN in backbone pre-training"
        return "SEEN in fine-tuning + backbone"
    rows = []
    for s in ("S", "B"):
        m = (PK.set == s).values & np.isfinite(T).all(1)
        avail = {n: P for n, P in models.items() if np.isfinite(P[m]).all(1).mean() > 0.9}
        for P in avail.values(): m &= np.isfinite(P).all(1)
        for name, P in avail.items():
            r = sc.metrics(P[m], T[m])
            rows.append(dict(test_set=f"{s} (fold {'3' if s == 'S' else '1'})", model=name,
                             these_peaks_for_this_model=seen(s, name),
                             peaks=int(m.sum()), across_peak_mean_r=round(r["across_mean"], 3), deviation_r=round(r["dev_r"], 3)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(f"{B}/bmmc_fold3/score_fold3.tsv", sep="\t", index=False)
    print(f"\nBolero-10M pseudobulks used (pure + metacell-disjoint): {len(ok)} of 369")


if __name__ == "__main__":
    main()
