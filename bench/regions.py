"""Bolero FOLD_0 test windows, reproduced from bolero.tl.model.borzoi.utils.BorzoiRegions.get_train_valid_test_regions."""
import gzip, numpy as np, pandas as pd, pyranges as pr, sys
PKG = "__BENCH_ROOT__/venv/lib/python3.12/site-packages/bolero/pkg_data/borzoi"
L = 524288; CROP = 512   # output = 16352 bins * 32 bp = 523,264 bp, i.e. 512 bp trimmed per side
FOLDS = {"train": [2,3,4,5,6,7], "valid": [0], "test": [1]}

def chrom_sizes(fai):
    s = pd.read_csv(fai, sep="\t", header=None, usecols=[0,1], index_col=0)[1]
    return s

def test_windows(genome, fai):
    bed = pd.read_csv(f"{PKG}/{genome}_sequences.bed.gz", sep="\t", header=None, names=["Chromosome","Start","End","Fold"])
    if genome not in ("hg38","mm10"):
        bed = bed.groupby("Chromosome").apply(lambda d: d.sort_values("Start").iloc[1:-1]).reset_index(drop=True)
    bed["Fold"] = bed["Fold"].str[4:].astype(int); bed["Name"] = bed.index
    cs = chrom_sizes(fai); bed = bed[bed.Chromosome.isin(cs.index)].copy()
    gen = pr.PyRanges(pd.DataFrame({"Chromosome": cs.index, "Start": 0, "End": cs.values}))
    null = gen.subtract(pr.PyRanges(bed[["Chromosome","Start","End"]]))
    c = (bed.Start + bed.End)//2
    w = bed.copy(); w["Start"] = c - L//2; w["End"] = c + L//2
    w = w[(w.Start >= 0) & (w.End <= w.Chromosome.map(cs))]
    hit = pr.PyRanges(w).overlap(null).df
    if len(hit): w = w[~w.Name.isin(hit.Name)]
    parts = {k: w[w.Fold.isin(v)] for k, v in FOLDS.items()}
    def drop(a, b, c):
        pa = pr.PyRanges(a); bad = set()
        for o in (b, c):
            ov = pa.overlap(pr.PyRanges(o)).df
            if len(ov): bad |= set(ov.Name)
        return a[~a.Name.isin(bad)]
    test = drop(parts["test"], parts["train"], parts["valid"])
    return test.sort_values(["Chromosome","Start"]).reset_index(drop=True)

def tile(test):
    """Greedy subset whose 523,264-bp output ranges do not overlap."""
    keep = []
    for chrom, d in test.groupby("Chromosome", sort=False):
        last_end = -1
        for _, r in d.sort_values("Start").iterrows():
            os_, oe = r.Start + CROP, r.End - CROP
            if os_ >= last_end:
                keep.append(r); last_end = oe
    t = pd.DataFrame(keep).reset_index(drop=True)
    t["OutStart"] = t.Start + CROP; t["OutEnd"] = t.End - CROP
    return t

def assign_peaks(tiles, peaks):
    """peaks: DataFrame Chromosome/Start/End (+ index). Returns peaks fully inside one tile's output range."""
    rows = []
    for i, r in tiles.iterrows():
        d = peaks[(peaks.Chromosome == r.Chromosome) & (peaks.Start >= r.OutStart) & (peaks.End <= r.OutEnd)]
        if len(d): rows.append(d.assign(tile=i))
    return pd.concat(rows) if rows else peaks.iloc[:0].assign(tile=[])

if __name__ == "__main__":
    for g, fai in [("hg38", "__BENCH_ROOT__/external/zemke_train/ref/hg38.analysisSet.fa.fai"),
                   ("mm10", "__BENCH_ROOT__/external/genome/mm10.fa.fai")]:
        t = test_windows(g, fai); ti = tile(t)
        out = f"__BENCH_ROOT__/bench/{g}_fold1_tiles.tsv"; ti.to_csv(out, sep="\t", index=False)
        print(g, "clean test windows", len(t), "| non-overlapping tiles", len(ti), "| covered Mb", round((ti.OutEnd-ti.OutStart).sum()/1e6,1))


def train_windows(genome, fai):
    """Same construction as test_windows, returning the TRAIN windows (folds 2-7) that
    survive Bolero's overlap removal against valid and test."""
    bed = pd.read_csv(f"{PKG}/{genome}_sequences.bed.gz", sep="\t", header=None, names=["Chromosome","Start","End","Fold"])
    bed["Fold"] = bed["Fold"].str[4:].astype(int); bed["Name"] = bed.index
    cs = chrom_sizes(fai); bed = bed[bed.Chromosome.isin(cs.index)].copy()
    gen = pr.PyRanges(pd.DataFrame({"Chromosome": cs.index, "Start": 0, "End": cs.values}))
    null = gen.subtract(pr.PyRanges(bed[["Chromosome","Start","End"]]))
    c = (bed.Start + bed.End)//2
    w = bed.copy(); w["Start"] = c - L//2; w["End"] = c + L//2
    w = w[(w.Start >= 0) & (w.End <= w.Chromosome.map(cs))]
    hit = pr.PyRanges(w).overlap(null).df
    if len(hit): w = w[~w.Name.isin(hit.Name)]
    parts = {k: w[w.Fold.isin(v)] for k, v in FOLDS.items()}
    pa = pr.PyRanges(parts["train"]); bad = set()
    for o in (parts["valid"], parts["test"]):
        ov = pa.overlap(pr.PyRanges(o)).df
        if len(ov): bad |= set(ov.Name)
    tr = parts["train"][~parts["train"].Name.isin(bad)]
    return tr.sort_values(["Chromosome","Start"]).reset_index(drop=True)
