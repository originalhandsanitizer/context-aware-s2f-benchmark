"""Row 1 of the 2x2 (SEEN DNA): Bolero TRAIN windows (folds 2-7, after its overlap removal).
Same tiling, peaks, truth and states as the test-window runs; only the windows change.
Tiles are subsampled evenly to keep the peak count comparable to the fold1 runs."""
import numpy as np, pandas as pd, joblib, h5py, anndata as ad
from regions import train_windows, tile, assign_peaks
from prep_hippo import aligned_tiles
from prep_stim import SNAP, TARGET, CTRL

B = "__BENCH_ROOT__"
NC = "__BENCH_ROOT__/external/zemke_train/noise_ceiling"
FAI = {"hg38": "__BENCH_ROOT__/external/zemke_train/ref/hg38.analysisSet.fa.fai",
       "mm10": "__BENCH_ROOT__/external/genome/mm10.fa.fai"}
NT = {"hg38": 600, "mm10": 184}       # fold1 runs used 595 (hg38) and 184 (mm10, every 3rd) tiles

for g in ["hg38", "mm10"]:
    t = tile(train_windows(g, FAI[g]))
    t.to_csv(f"{B}/bench/{g}_train_tiles.tsv", sep="\t", index=False)
    a = aligned_tiles(f"{B}/bench/{g}_train_tiles.tsv")
    a = a.iloc[np.linspace(0, len(a) - 1, NT[g]).round().astype(int)].reset_index(drop=True)
    a.to_csv(f"{B}/bench/{g}_train_tiles_aligned.tsv", sep="\t", index=False)
    print(g, "train tiles", len(t), "-> used", len(a), flush=True)

# hippocampus peaks (same order as repcounts_pooled.npz)
tiles = pd.read_csv(f"{B}/bench/hg38_train_tiles_aligned.tsv", sep="\t")
rows = [l.split()[:3] for l in open(f"{NC}/consensus_peaks.bed")]
pk = pd.DataFrame(rows, columns=["Chromosome", "Start", "End"]); pk[["Start", "End"]] = pk[["Start", "End"]].astype(int)
pk = pk.sort_values(["Chromosome", "Start"], kind="stable").reset_index(drop=True); pk["pid"] = np.arange(len(pk))
ins = assign_peaks(tiles, pk); ins[["tile", "pid", "Chromosome", "Start", "End"]].to_csv(f"{B}/bench/hippo_train_peaks.tsv", sep="\t", index=False)
print("hippo train peaks", len(ins), flush=True)

# stimulation datasets: peaks + truth on train tiles
tiles = pd.read_csv(f"{B}/bench/mm10_train_tiles_aligned.tsv", sep="\t")
for d in ["KA", "EE", "MultipleSclerosis", "Fear", "Stress"]:
    full = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
    annot = full["pseudobulk_annot"].copy(); cls_col, grp_col = annot.columns[0], annot.columns[1]
    annot["is_ctrl"] = annot[grp_col].isin(CTRL[d]); prefix = f"{d}.MetaCell"
    x = ad.read_h5ad(f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad", backed="r")
    v = x.var_names.str.extract(r"^(chr[^:]+):(\d+)-(\d+)$")
    p = pd.DataFrame({"Chromosome": v[0].values, "Start": v[1].astype(int).values, "End": v[2].astype(int).values, "pid": np.arange(x.shape[1])})
    ins = assign_peaks(tiles, p).sort_values("pid")
    ins[["tile", "pid", "Chromosome", "Start", "End"]].to_csv(f"{B}/bench/{d}_train_peaks.tsv", sep="\t", index=False)
    cols = ins.pid.values; mc = list(x.obs_names); x.file.close()
    with h5py.File(f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad", "r") as h:
        X = h["X"]; M = np.zeros((X.shape[0], len(cols)), np.float32)
        for s in range(0, X.shape[0], 64):
            M[s:s + 64] = X[s:s + 64][:, cols]
    idx = {m: i for i, m in enumerate(mc)}; nfr = full["meta_cell_n_frags"]; names = list(annot.index)
    truth = np.zeros((len(names), len(cols)), np.float32)
    for i, pb in enumerate(names):
        mcs = full["pseudobulk_records"][pb]["cluster_ids"][prefix]
        truth[i] = M[[idx[m] for m in mcs]].sum(0) * TARGET / float(nfr.loc[mcs].sum())
    np.savez_compressed(f"{B}/bench/{d}_truth_train.npz", names=np.array(names), peak_id=cols, truth=truth,
                        cls=annot[cls_col].values.astype(str), grp=annot[grp_col].values.astype(str), is_ctrl=annot.is_ctrl.values)
    print(d, "train peaks", len(ins), flush=True)
