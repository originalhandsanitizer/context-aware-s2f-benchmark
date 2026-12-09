"""Inputs for the scooby Fig. 2 (a, c-e) benchmark on NeurIPS BMMC, for scooby and Bolero.

Gene sets (each model is held out on a different Borzoi fold, so both sets are scored):
  S  scooby's own test genes (test_gene_sequences.csv; Borzoi fold3). Unseen by scooby and by its
     Borzoi backbone. Bolero FOLD_0 trains on fold3, so Bolero has seen this sequence.
  B  Bolero's own test genes (fold1 gene regions of BorzoiGeneRegions, split 0, overlap-removed).
     Unseen by Bolero's fine-tuning (its Flashzoi backbone trained on fold1). scooby trains on fold1.

Truth (one truth for both models, exactly scooby's): per cell type, RNA coverage from scooby's
pseudobulk bigwigs (plus/minus), /90 read length, 32-bp bin sums, squashed and unsquashed as in
onTheFlyPseudobulkDataset, summed over the exon bins of the gene's 196,608-bp centred window
(Transcriptome.output_slice); ATAC = insertions (atac.<ct>.bw) summed over each peak.

Windows: scooby gets gene-centred windows (its own) and 196,608-bp tiles for peaks; Bolero gets its own
gene regions (BorzoiGeneRegions, minus-strand reverse-complemented) and 523,264-bp output tiles for peaks.
"""
import gzip, re, collections, numpy as np, pandas as pd, pyranges as pr, joblib, pyBigWig, os

R = "__BENCH_ROOT__"
D = f"{R}/scooby_bench/data/scooby_training_data"
OUT = f"{R}/scooby_bench/sets"
SNAP = f"{R}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
GTF = f"{R}/scooby_bench/data/ref/gencode.v32.annotation.gtf.gz"
FAI = "__BENCH_ROOT__/external/zemke_train/ref/hg38.analysisSet.fa.fai"
PKG = f"{R}/venv/lib/python3.12/site-packages/bolero/pkg_data/borzoi"
L, SW, NBIN, CROP = 524288, 196608, 6144, 512
BOUT = L - 2 * CROP                       # Bolero output span, 16352 bins
CAP = 12                                  # Bolero pseudobulks per cell type
os.makedirs(OUT, exist_ok=True)
CT = sorted(pd.read_parquet(f"{D}/celltype_fixed.pq").celltype)            # 21 scooby names
fname = lambda c: c.replace(" ", "_").replace("G/M_prog", "G+M_prog").replace("MK/E_prog", "MK+E_prog")
bolero_name = lambda c: re.sub(r"[^A-Za-z0-9]", "_", c)                   # 'CD14+ Mono' -> 'CD14__Mono'


def read_gtf():
    """scooby Transcriptome (genes keyed by gene_name, union of exons) + gene features keyed by id."""
    ex = collections.defaultdict(list); first = {}; genes = []
    for line in gzip.open(GTF, "rt"):
        if line[0] == "#":
            continue
        a = line.split("\t")
        if a[2] not in ("exon", "gene"):
            continue
        kv = dict(re.findall(r'(\S+) "([^"]*)"', a[8]))
        if a[2] == "gene":
            genes.append((kv["gene_id"].split(".")[0], kv["gene_name"], a[0], int(a[3]) - 1, int(a[4]), a[6], kv["gene_type"]))
        else:
            n = kv["gene_name"]
            first.setdefault(n, (a[0], a[6]))
            ex[n].append((int(a[3]) - 1, int(a[4])))
    merged = {}
    for n, iv in ex.items():                        # IntervalTree.merge_overlaps (touching intervals stay apart)
        iv = sorted(iv); m = [list(iv[0])]
        for s, e in iv[1:]:
            if s < m[-1][1]:
                m[-1][1] = max(m[-1][1], e)
            else:
                m.append([s, e])
        merged[n] = m
    g = pd.DataFrame(genes, columns=["gene_id", "gene_name", "Chromosome", "Start", "End", "Strand", "gene_type"])
    return merged, first, g


def output_slice(exons, ws):
    b = []
    for s, e in exons:
        s0, e0 = max(0, s - ws), max(0, e - ws)
        a0, a1 = min(int(np.round(s0 / 32)), NBIN), min(int(np.round(e0 / 32)), NBIN)
        b.extend(range(a0, a1))
    return np.array(b, dtype=np.int64)


def squash_unsquash(x):
    """onTheFlyPseudobulkDataset._process_paths (from the bin sums on) followed by undo_squashed_scale."""
    s = (1 + x) ** 0.75 - 1
    m = s > 384; s[m] = 384 - 1 + np.sqrt(s[m] - 384 + 1)
    s = np.clip(s, -768, 768)
    m = s > 384; s[m] = (s[m] - 384) ** 2 + 384
    return (s + 1) ** (4 / 3) - 1


def bolero_gene_regions():
    """BorzoiGeneRegions.borzoi_regions + get_train_valid_test_regions(split 0), hg38."""
    bed = pd.read_feather(f"{PKG}/gene_regions/hg38.GeneBorzoiRegion.feather")
    bed["Name"] = bed["Name"].map(lambda n: n.split(".")[0])
    bed = bed.groupby("Chromosome", observed=True)[bed.columns].apply(lambda d: d.sort_values("Start").iloc[1:-1]).reset_index(drop=True)
    bed = bed.drop_duplicates(subset="Name").reset_index(drop=True)
    plus = bed.Strand == "+"
    bed["MaskStart"] = np.where(plus, bed.GeneStart - bed.Start, bed.End - bed.GeneEnd) - 1
    bed["MaskEnd"] = np.where(plus, np.minimum(bed.GeneEnd - bed.Start, L), np.minimum(bed.End - bed.GeneStart, L))
    r = bed[bed.Fold != "."].copy(); r["Fold"] = r.Fold.astype(int); r["Original_Name"] = r.index
    parts = {k: r[r.Fold.isin(v)] for k, v in {"train": [2, 3, 4, 5, 6, 7], "valid": [0], "test": [1]}.items()}

    def drop(a, b, c):
        pa = pr.PyRanges(a); bad = set()
        for o in (b, c):
            ov = pa.overlap(pr.PyRanges(o)).df
            if len(ov): bad |= set(ov.Original_Name)
        return a[~a.Original_Name.isin(bad)]
    test = drop(parts["test"], parts["train"], parts["valid"])
    return bed, set(test.Name)


def greedy_tiles(peaks, out_len, flank, cs):
    """Non-overlapping output tiles anchored at the first unassigned peak (start 32-aligned)."""
    tiles, assign = [], np.full(len(peaks), -1)
    for chrom, d in peaks.groupby("Chromosome", sort=False):
        i = 0; idx = d.index.values; st = d.Start.values; en = d.End.values
        while i < len(idx):
            os_ = st[i] - 1024; os_ -= os_ % 32
            os_ = max(os_, flank); os_ = min(os_, cs[chrom] - flank - out_len)
            j = i
            while j < len(idx) and en[j] <= os_ + out_len:
                if st[j] >= os_:
                    assign[idx[j]] = len(tiles)
                j += 1
            tiles.append((chrom, os_ - flank, os_ + out_len + flank, os_, os_ + out_len))
            i = max(j, i + 1)
    t = pd.DataFrame(tiles, columns=["Chromosome", "Start", "End", "OutStart", "OutEnd"])
    return t, assign


def main():
    cs = pd.read_csv(FAI, sep="\t", header=None, index_col=0)[1]
    exons, first, gfeat = read_gtf()
    bed, btest = bolero_gene_regions()
    id2region = bed.set_index("Name")

    # ---- gene sets
    S = pd.read_csv(f"{D}/test_gene_sequences.csv", sep="\t", header=None, names=["Chromosome", "Start", "End", "gene_name", "Strand"])
    S["set"] = "S"
    gB = gfeat[gfeat.gene_id.isin(btest)].copy()
    nm = gfeat.gene_name.value_counts(); gB = gB[gB.gene_name.map(nm) == 1]        # unambiguous names only
    c = (gB.Start + gB.End) // 2
    B = pd.DataFrame({"Chromosome": gB.Chromosome, "Start": c - SW // 2, "End": c + SW // 2,
                      "gene_name": gB.gene_name, "Strand": gB.Strand, "set": "B"})
    G = pd.concat([S, B], ignore_index=True)
    G = G[(G.Start - (L - SW) // 2 >= 0) & (G.End + (L - SW) // 2 <= G.Chromosome.map(cs))]
    G = G[G.gene_name.isin(exons)].reset_index(drop=True)
    G["bins"] = [output_slice(exons[n], s) for n, s in zip(G.gene_name, G.Start)]
    G = G[G.bins.map(len) > 0].reset_index(drop=True)
    # Bolero gene region: the gene_id with this name on this chromosome
    name2id = gfeat.groupby(["gene_name", "Chromosome"]).gene_id.apply(list).to_dict()
    def bid(r):
        ids = [i for i in name2id.get((r.gene_name, r.Chromosome), []) if i in id2region.index]
        return ids[0] if len(ids) == 1 else None
    G["gene_id"] = [bid(r) for r in G.itertuples()]
    G["bolero_fold"] = [str(id2region.loc[i, "Fold"]) if i else "" for i in G.gene_id]
    print(G.groupby("set").size().to_dict(), "| with Bolero region:", G[G.gene_id.notna()].groupby("set").size().to_dict())
    print("Bolero fold of S genes:", G[G.set == "S"].bolero_fold.value_counts().to_dict())
    print("Bolero fold of B genes:", G[G.set == "B"].bolero_fold.value_counts().to_dict())

    # ---- RNA truth (genes x cell types)
    T = np.zeros((len(G), len(CT)), np.float64)
    for j, ct in enumerate(CT):
        bws = {s: pyBigWig.open(f"{D}/pseudobulks/{p}.{fname(ct)}.bw") for s, p in (("+", "plus"), ("-", "minus"))}
        for i, r in enumerate(G.itertuples()):
            b = r.bins; lo, hi = b.min(), b.max() + 1
            v = np.nan_to_num(bws[r.Strand].values(r.Chromosome, r.Start + lo * 32, r.Start + hi * 32, numpy=True)) / 90
            x = squash_unsquash(v.reshape(-1, 32).sum(1).astype(np.float32).astype(np.float64))
            T[i, j] = x[b - lo].sum()
        print("rna truth", ct, flush=True)
    G["bins"] = G.bins.map(lambda b: b.tolist())
    G.to_pickle(f"{OUT}/genes.pkl"); np.save(f"{OUT}/rna_truth.npy", T)

    # ---- Bolero gene windows (its own regions)
    BG = id2region.loc[G.gene_id.dropna().unique(), ["Chromosome", "Start", "End", "Strand", "MaskStart", "MaskEnd", "Fold"]].reset_index()
    BG.to_csv(f"{OUT}/bolero_gene_regions.tsv", sep="\t", index=False)

    # ---- peaks: S = scooby test peaks; B = scooby's peak set inside Bolero's clean fold1 test tiles
    allpk = pd.read_csv(f"{D}/atac_peaks.csv")[["Chromosome", "Start", "End"]]
    Spk = pd.read_csv(f"{D}/test_peaks.csv")[["Chromosome", "Start", "End"]]; Spk["set"] = "S"
    bt = pd.read_csv(f"{R}/bench/hg38_fold1_tiles_aligned.tsv", sep="\t")
    keep = np.zeros(len(allpk), bool)
    for r in bt.itertuples():
        keep |= ((allpk.Chromosome == r.Chromosome) & (allpk.Start >= r.OutStart) & (allpk.End <= r.OutEnd)).values
    Bpk = allpk[keep].copy(); Bpk["set"] = "B"
    P = pd.concat([Spk, Bpk]).drop_duplicates(["Chromosome", "Start", "End"]).sort_values(["Chromosome", "Start"]).reset_index(drop=True)
    P["pid"] = np.arange(len(P))
    print("peaks:", P.groupby("set").size().to_dict())
    A = np.zeros((len(P), len(CT)))
    for j, ct in enumerate(CT):
        bw = pyBigWig.open(f"{D}/pseudobulks/atac.{fname(ct)}.bw")
        A[:, j] = [bw.stats(r.Chromosome, int(r.Start), int(r.End), type="sum", exact=True)[0] or 0.0 for r in P.itertuples()]
    np.save(f"{OUT}/atac_truth.npy", A)
    st, sa = greedy_tiles(P, NBIN * 32, (L - SW) // 2, cs)
    bt2, ba = greedy_tiles(P, BOUT, CROP, cs)
    P["scooby_tile"], P["bolero_tile"] = sa, ba
    P.to_csv(f"{OUT}/peaks.tsv", sep="\t", index=False)
    st.to_csv(f"{OUT}/scooby_tiles.tsv", sep="\t", index=False); bt2.to_csv(f"{OUT}/bolero_tiles.tsv", sep="\t", index=False)
    P.rename(columns={"bolero_tile": "tile"})[["tile", "pid", "Chromosome", "Start", "End"]].to_csv(f"{OUT}/bolero_peaks_infer.tsv", sep="\t", index=False)
    print("tiles: scooby", len(st), "bolero", len(bt2), "| unassigned", (sa < 0).sum(), (ba < 0).sum())

    # ---- Bolero states: NeurIPSBMMC pseudobulks, <= CAP per cell type
    rec = joblib.load(f"{SNAP}/pseudobulk/condition/NeurIPSBMMC/pseudobulk_records_and_cond.cov5000000.joblib")
    ann = rec["pseudobulk_annot"]; rng = np.random.default_rng(0)
    sel = []
    for k, d in ann.groupby("subclass"):
        ids = sorted(d.index); sel += list(rng.choice(ids, min(CAP, len(ids)), replace=False))
    mcs = sorted({m for r in rec["pseudobulk_records"].values() for m in r["cluster_ids"]["NeurIPSBMMC.MetaCell"]})
    p0 = rec["meta_cell_emb"].loc[list(np.random.default_rng(42).choice(mcs, min(1000, len(mcs)), replace=False))].values.mean(0)
    cell = np.stack([np.concatenate([p0, rec["pseudobulk_records"][p]["embedding"]]) for p in sel]).astype(np.float32)
    b2s = {bolero_name(c): c for c in CT}
    joblib.dump({"names": sel, "cell": cell, "cond": None, "celltype": [b2s[s] for s in ann.loc[sel, "subclass"]]},
                f"{OUT}/bolero_states.joblib")
    print(len(sel), "Bolero states")


if __name__ == "__main__":
    main()
