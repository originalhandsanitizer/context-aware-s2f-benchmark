"""Published Scooby (johahi/neurips-scooby), whole-gene readout: one value per gene that counts the whole gene body
(exons + introns), to match Bolero's truth (whole-gene 10x counts) and Bolero's gene-count head.
Gene span = exactly Bolero's gene mask from scooby_bench/sets/bolero_gene_regions.tsv: the mask is in strand-oriented
window coordinates, so genomic span = [Start+MaskStart, Start+MaskEnd) on +, [End-MaskEnd, End-MaskStart) on -.
Genes = Scooby's test genes (set S) that are fold 3 in Bolero's table (as in rna_compare.py).
Spans longer than Scooby's 196,608-bp output are tiled with ceil(span/196,608) adjacent output windows centred on the
gene. Everything else as scooby_bench/run_scooby.py: 524,288-bp input, fwd + RC averaged on the squashed scale,
every cell decoded with its own embedding and summed per cell type, undo_squashed_scale(clip_soft=5) on the gene's
strand track; per gene the bins inside the span are summed, weighted by bp overlap.
Output npz: idx (rows of genes.pkl), pred (genes x cell types), celltypes, span (bp), nwin.
"""
import os, sys, argparse, time, glob, numpy as np, pandas as pd, torch, torch.nn.functional as F, pysam

R = "__BENCH_ROOT__"
D = f"{R}/scooby_bench/data/scooby_training_data"
SETS = os.environ.get("BENCH_SETS", f"{R}/scooby_bench/sets")       # BENCH_SETS=fold4/sets scores the other held-out fold
FOLD = os.environ.get("BENCH_FOLD", "3")
FA = "__BENCH_ROOT__/external/zemke_train/ref/hg38.analysisSet.fa"
L, SW, NBIN = 524288, 196608, 6144
FLANK = (L - SW) // 2
LUT = np.zeros((256, 4), np.float32)
for i, b in enumerate("ACGT"):
    LUT[ord(b), i] = 1


def onehot(fa, chrom, s, e):
    n = fa.get_reference_length(chrom); a, b = max(s, 0), min(e, n)
    x = np.zeros((e - s, 4), np.float32)
    if b > a:
        x[a - s:b - s] = LUT[np.frombuffer(fa.fetch(chrom, a, b).upper().encode(), np.uint8)]
    return torch.from_numpy(x.T.copy())[None]                       # (1, 4, L)


def undo_squashed_scale(x, clip_soft):
    x = x.clone(); m = x > clip_soft
    if m.any():
        x[m] = (x[m] - clip_soft) ** 2 + clip_soft
    return (x + 1) ** (4 / 3) - 1


def gene_spans():
    G = pd.read_pickle(f"{SETS}/genes.pkl")
    RG = pd.read_csv(f"{SETS}/bolero_gene_regions.tsv", sep="\t").drop_duplicates("Name").set_index("Name")
    ids = np.where(G.use.values & (G.set == "S").values & (G.bolero_fold.astype(str) == FOLD).values & G.gene_id.isin(RG.index).values)[0]
    rows = []
    for i in ids:
        g = G.iloc[i]; q = RG.loc[g.gene_id]
        s, e = (q.Start + q.MaskStart, q.Start + q.MaskEnd) if q.Strand == "+" else (q.End - q.MaskEnd, q.End - q.MaskStart)
        rows.append((i, q.Chromosome, int(s), int(e), q.Strand))
    return pd.DataFrame(rows, columns=["idx", "Chromosome", "g0", "g1", "Strand"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from scooby.modeling import Scooby
    from borzoi_pytorch.config_borzoi import BorzoiConfig
    import safetensors.torch as sft
    dev = torch.device("cuda")
    p = glob.glob(f"{os.environ['HF_HOME']}/hub/models--johahi--neurips-scooby/snapshots/*")[0]
    m = Scooby(BorzoiConfig.from_pretrained(p), cell_emb_dim=14, embedding_dim=1920, n_tracks=3,
               return_center_bins_only=True, disable_cache=True, use_transform_borzoi_emb=True)
    m.load_state_dict(sft.load_file(f"{p}/model.safetensors"), strict=True)
    m = m.to(dev).eval()
    emb = pd.read_parquet(f"{D}/embedding_no_val_genes_new.pq")
    cti = pd.read_parquet(f"{D}/celltype_fixed.pq").sort_values("celltype")
    CT = list(cti.celltype)
    dec = []
    with torch.no_grad():
        for idx in cti.cellindex:
            e = torch.from_numpy(np.vstack(emb.iloc[idx]["embedding"].values)).float()[None].to(dev)
            w, b = m.forward_cell_embs_only(e)
            dec.append((w[0].half(), b[0].half()))
    fa = pysam.FastaFile(FA)

    def seq_embs(chrom, ws):
        x = onehot(fa, chrom, ws - FLANK, ws + SW + FLANK).to(dev)
        xr = torch.flip(x, (1, 2))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return m.forward_seq_to_emb(x), m.forward_seq_to_emb(xr)

    def decode(ef, er, w, b, bins):
        rb = NBIN - 1 - bins
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            of = F.softplus(F.conv1d(ef[:, :, bins], w, b))[0]
            orr = F.softplus(F.conv1d(er[:, :, rb], w, b))[0]
        of = of.float().view(-1, 3, len(bins)); orr = orr.float().view(-1, 3, len(bins))
        orr = orr[:, [1, 0, 2]]
        return (of + orr) / 2

    S = gene_spans().iloc[a.shard::a.nshard]
    if a.limit:
        S = S.iloc[:a.limit]
    P = np.zeros((len(S), len(CT))); NW = np.zeros(len(S), int)
    t0 = time.time()
    for n, r in enumerate(S.itertuples()):
        span = r.g1 - r.g0; k = -(-span // SW); NW[n] = k
        w0 = (r.g0 + r.g1) // 2 - k * SW // 2
        tr = 0 if r.Strand == "+" else 1
        for t in range(k):
            ws = w0 + t * SW
            s0, e0 = max(r.g0, ws) - ws, min(r.g1, ws + SW) - ws
            bb = np.arange(s0 // 32, (e0 - 1) // 32 + 1)
            ov = torch.as_tensor((np.minimum(bb * 32 + 32, e0) - np.maximum(bb * 32, s0)) / 32, device=dev, dtype=torch.float32)
            bins = torch.as_tensor(bb, device=dev)
            ef, er = seq_embs(r.Chromosome, ws)
            for j, (w, b) in enumerate(dec):
                tot = 0.0
                for s in range(0, w.shape[0], a.chunk * 3):
                    o = decode(ef, er, w[s:s + a.chunk * 3], b[s:s + a.chunk * 3], bins)
                    tot += (undo_squashed_scale(o[:, tr], 5) * ov).sum().item()
                P[n, j] += tot
        if n % 50 == 0:
            print(f"gene {n}/{len(S)} span {span} nwin {k} {(time.time()-t0)/(n+1):.2f}s/gene", flush=True)
    np.savez(a.out, idx=S.idx.values, pred=P, celltypes=np.array(CT), span=(S.g1 - S.g0).values, nwin=NW)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
