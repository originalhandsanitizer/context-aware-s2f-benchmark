"""Inputs for the hippocampus (Zemke 2024 = Bolero 'HumanBrainAging') seen-state test.

tiles   Bolero FOLD_0 clean test windows (regions.py), start floored to a 32-bp boundary
peaks   the 455,581 consensus cCREs, in the exact order of noise_ceiling/repcounts_pooled.npz
        (chromosomes string-sorted, starts sorted; split_rep_counts.py), kept if fully inside
        one tile's 523,264-bp output range
states  the 107 pseudobulks the authors flagged Inference=True (<= 8 per subclass, spread over
        the four age groups). Training sampled all 2,099, these included.
"""
import numpy as np, pandas as pd, joblib
from regions import assign_peaks

B = "__BENCH_ROOT__"
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
NC = "__BENCH_ROOT__/external/zemke_train/noise_ceiling"
L, CROP = 524288, 512


def aligned_tiles(path):
    t = pd.read_csv(path, sep="\t")
    t["Start"] = t.Start - t.Start % 32
    t["End"] = t.Start + L
    t["OutStart"], t["OutEnd"] = t.Start + CROP, t.End - CROP
    return t


def background_embedding(rec, prefix, n=1000, seed=42):
    """tutorial 05, Part 3: the metacells behind reference.bw"""
    mcs = sorted({m for r in rec["pseudobulk_records"].values() for m in r["cluster_ids"][prefix]})
    rng = np.random.default_rng(seed)
    pick = list(rng.choice(mcs, min(n, len(mcs)), replace=False))
    return rec["meta_cell_emb"].loc[pick].values.mean(0), pick


if __name__ == "__main__":
    tiles = aligned_tiles(f"{B}/bench/hg38_fold1_tiles.tsv")
    tiles.to_csv(f"{B}/bench/hg38_fold1_tiles_aligned.tsv", sep="\t", index=False)

    rows = [l.split()[:3] for l in open(f"{NC}/consensus_peaks.bed")]
    pk = pd.DataFrame(rows, columns=["Chromosome", "Start", "End"])
    pk[["Start", "End"]] = pk[["Start", "End"]].astype(int)
    pk = pk.sort_values(["Chromosome", "Start"], kind="stable").reset_index(drop=True)
    pk["pid"] = np.arange(len(pk))
    inside = assign_peaks(tiles, pk)
    inside[["tile", "pid", "Chromosome", "Start", "End"]].to_csv(f"{B}/bench/hippo_test_peaks.tsv", sep="\t", index=False)
    print(f"{len(inside):,} of {len(pk):,} consensus peaks inside {inside.tile.nunique()} test tiles")

    rec = joblib.load(f"{SNAP}/pseudobulk/condition/HumanBrainAging/pseudobulk_records_and_cond.cov5000000.joblib")
    annot = rec["pseudobulk_annot"]
    sel = annot[annot.Inference].index.tolist()
    p0, _ = background_embedding(rec, "HumanBrainAging.MetaCell")
    pid2cond = {p: c for c, ps in rec["condition_to_related_pseudobulk"].items() for p in ps}
    cell = np.stack([np.concatenate([p0, rec["pseudobulk_records"][p]["embedding"]]) for p in sel]).astype(np.float32)
    age = np.array([[rec["condition_terms"][pid2cond[p]]["Age"]] for p in sel], dtype=np.float32)
    joblib.dump({"names": sel, "cell": cell, "cond": {"Age": age},
                 "subclass": annot.loc[sel, "subclass"].values, "age_group": annot.loc[sel, "age_group"].values},
                f"{B}/bench/hippo_states.joblib")
    print(len(sel), "states;", annot.loc[sel, "subclass"].value_counts().to_dict())
