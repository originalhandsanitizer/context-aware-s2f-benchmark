"""Genome-wide bigwig of Bolero's exact BMMC training signal (bulk_data_0 = p0): sum of all 861 whitelist metacells from the
32-bp parquet DB, divided by n_frags / target_cov (normalize_cov), blacklist +-96 bp set to 0 (MaskBlacklistAndClamp).
One constant value per 32-bp bin, so 'mean per 32 bp' of this bigwig is exactly Bolero's per-bin value.
Bins not covered by any Bolero region are 0. Output: p0_bmmc_whitelist861.bw"""
import time, numpy as np, joblib, pyBigWig
from bolero.tl.dataset.parquet_db import GenomeParquetDBNoParallel
from bolero.pp.genome import Genome
B = "__BENCH_ROOT__"
OLD = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87/reference_bigwig/NeurIPSBMMC/reference.bw"
OUT = f"{B}/scooby_ref/refcheck/p0_bmmc_whitelist861.bw"
R = joblib.load(f"{B}/bmmc_fold3/records_clean.cov5000000.joblib")
wl = list(R["ensemble_whitelist"]); scale = float(R["meta_cell_n_frags"].loc[wl].sum() / R["target_cov"])
db = GenomeParquetDBNoParallel(dataset_dir=f"{B}/bolerodata/store/standard/metacell_dataset/parquet/NeurIPSBMMC/NeurIPSBMMC-MetaCell-32bp")
rn = db.row_names[db.prefix_names[0]]
db.update_row_actor({"p0": sorted(int(rn.get_loc(c)) for c in wl)}, convert_row_name=False)
bl = Genome("hg38").blacklist_bed.df
sizes = pyBigWig.open(OLD).chroms()
L = db.region_lookup
out = pyBigWig.open(OUT, "w"); chroms = [c for c in sizes if c in set(L.Chromosome)]
out.addHeader([(c, sizes[c]) for c in chroms])
t0 = time.time(); tot = cov = 0
for c in chroms:
    n = sizes[c] // 32; arr = np.zeros(n, np.float32); seen = np.zeros(n, bool)
    rc = L[L.Chromosome == c].sort_values("Start"); pick, end = [], -1
    for r in rc.itertuples():
        if r.End > end: pick.append(r); end = r.End
    for k in range(0, len(pick), 40):
        ch = pick[k:k + 40]; data = db.query_regions(np.array([r.Name for r in ch]))
        for r, d in zip(ch, data):
            v = d[db.prefix_names[0]].toarray()[0] / scale
            a = r.Start // 32; b = min(a + len(v), n)
            arr[a:b] = v[:b - a]; seen[a:b] = True
    for s, e in bl[bl.Chromosome == c][["Start", "End"]].values:
        arr[max(0, (s - 96) // 32):min(n, (e + 96) // 32)] = 0
    out.addEntries(c, 0, values=arr, span=32, step=32)
    tot += n; cov += seen.sum()
    print(f"{c} regions {len(pick)} covered {seen.mean():.3f} {time.time()-t0:.0f}s", flush=True)
out.close()
print("done; genome fraction covered by Bolero regions", cov / tot, "scale", scale, flush=True)
