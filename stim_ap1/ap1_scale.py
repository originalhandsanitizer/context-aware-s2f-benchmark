"""Choose the z-scaling of the reconstructed per-pseudobulk AP-1 score and check it.

Candidates (raw = mean over the pseudobulk's cells of the cross-dataset per-cell MA0478.2 deviation, ap1_raw.py):
  z_within      z over all pseudobulks of the dataset's full record
  z_pooled      one mean / sd over every pseudobulk of the 42 training records (the five activity datasets enter
                with their control-only pseudobulks, as in training); the paper: "computed on one common scale
                across all datasets"
  z_pooled_full same, the five activity datasets with all their pseudobulks
Checks: (1) the five AIBSDev pseudobulks printed in tutorial 13 (group0-pseudobulk0..4 = -1.314, -1.352, -1.195,
-1.340, -1.269); (2) Trap+ vs Trap- in Fear per class and time (Extended Data Fig. 7c), AUROC over pseudobulks.
Writes stim_ap1/ap1_scores.tsv (the five activity datasets) and stim_ap1/ap1_calibration.tsv.
"""
import glob, json, os, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
B = "__BENCH_ROOT__"
ACT = ["KA", "EE", "Fear", "Stress", "MultipleSclerosis"]
TUT = pd.Series([-1.313889, -1.352320, -1.195127, -1.340319, -1.269483], index=[f"group0-pseudobulk{i}" for i in range(5)])
COL = "ap1_cross_mean"


def main():
    M = os.environ.get("MODELS", f"{B}/bolerodata/hf/models--arcinstitute--bolero-models/snapshots/47023a28a4fd647cbc4e99004bf76032dc15c9f6/BorzoiSignalMultiDS")
    recs = sorted({k.split("+")[0] if k.endswith("+Control") else k for k in json.load(open(f"{M}/Bolero10M+AP1/config.json"))["dataset_records"]})
    raw = {r: pd.read_csv(f"{B}/stim_ap1/raw/{r}.tsv", sep="\t", index_col=0) for r in recs}
    miss = [r for r in recs if r not in raw]; assert not miss, miss
    train = np.concatenate([(t[t.control_only] if r in ACT else t)[COL].values for r, t in raw.items()])
    full = np.concatenate([t[COL].values for t in raw.values()])
    mu, sd = train.mean(), train.std(); muf, sdf = full.mean(), full.std()
    print(f"records {len(raw)}, pseudobulks in training records {len(train)} (mean {mu:.3f}, sd {sd:.3f}); all {len(full)} (mean {muf:.3f}, sd {sdf:.3f})")
    out, cal = [], []
    for r, t in raw.items():
        x = t[COL]
        t = t.assign(z_within=(x - x.mean()) / x.std(ddof=0), z_pooled=(x - mu) / sd, z_pooled_full=(x - muf) / sdf)
        raw[r] = t
        if r in ACT:
            out.append(t.assign(dataset=r).reset_index())
    a = raw["AIBSDev"].loc[TUT.index]
    for c in ("z_within", "z_pooled", "z_pooled_full"):
        cal.append(dict(check="AIBSDev tutorial pseudobulks", scaling=c, value=f"ours {a[c].round(2).tolist()} vs tutorial {TUT.round(2).tolist()}",
                        mean_abs_err=float((a[c] - TUT).abs().mean()), spearman=float(a[c].rank().corr(TUT.rank()))))
    f = raw["Fear"]
    for cls in ("DG", "CA1", "CA3"):
        for tm in ("24hr", "48hr", "10d"):
            p, n = f[(f.majorclass == cls) & (f.ExpGroup == f"{tm}_Trap")], f[(f.majorclass == cls) & (f.ExpGroup == f"{tm}_Neg")]
            if len(p) and len(n):
                u = mannwhitneyu(p.z_pooled, n.z_pooled)
                cal.append(dict(check=f"Fear {cls} {tm} Trap+ vs Trap-", scaling="z_pooled",
                                value=f"Trap+ median {p.z_pooled.median():.2f} (n={len(p)}), Trap- {n.z_pooled.median():.2f} (n={len(n)})",
                                auroc=u.statistic / (len(p) * len(n)), p=u.pvalue))
    S = pd.concat(out)[["dataset", "pseudobulk", "n_cells", COL, "z_within", "z_pooled", "z_pooled_full", "control_only"]]
    S.to_csv(f"{B}/stim_ap1/ap1_scores.tsv", sep="\t", index=False, float_format="%.4f")
    C = pd.DataFrame(cal); C.to_csv(f"{B}/stim_ap1/ap1_calibration.tsv", sep="\t", index=False, float_format="%.3g")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120); print(C.to_string(index=False))
    per = pd.DataFrame([dict(record=r, n=len(t), raw_mean=t[COL].mean(), raw_sd=t[COL].std(), z_pooled_min=t.z_pooled.min(),
                             z_pooled_max=t.z_pooled.max()) for r, t in raw.items()])
    per.to_csv(f"{B}/stim_ap1/ap1_records.tsv", sep="\t", index=False, float_format="%.3f")
    print(per.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
