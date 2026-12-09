"""scooby (johahi/neurips-scooby) pseudobulk predictions for the 21 NeurIPS BMMC cell types.

Follows scooby_reproducibility notebooks/figure2 (FastEvaluator / Evaluate_Model):
  - 524,288-bp input centred on the 196,608-bp window, forward + reverse complement, outputs averaged
    on the model's (squashed) scale after flipping the RC bins and swapping its plus/minus tracks
  - every cell of a cell type is decoded with its own embedding (embedding_no_val_genes_new.pq)
  - RNA: undo_squashed_scale(clip_soft=5) on the gene's strand track, summed over the exon bins
    (Transcriptome.output_slice, duplicates kept) and over the cells of the cell type
  - ATAC: track 3 x 20, summed over the cells of the cell type; per peak, bins weighted by bp overlap
Only the sequence embedding is computed per window; the cell decoders are a 1x1 conv on it.
"""
import os, sys, argparse, time, numpy as np, pandas as pd, torch, torch.nn.functional as F, pysam

R = "__BENCH_ROOT__"
D = f"{R}/scooby_bench/data/scooby_training_data"
SETS = os.environ.get("BENCH_SETS", f"{R}/scooby_bench/sets")       # BENCH_SETS=fold4/sets scores the other held-out fold
FA = "__BENCH_ROOT__/external/zemke_train/ref/hg38.analysisSet.fa"
L, SW, NBIN = 524288, 196608, 6144
FLANK = (L - SW) // 2
LUT = np.zeros((256, 4), np.float32)
for i, b in enumerate("ACGT"):
    LUT[ord(b), i] = 1


def onehot(fa, chrom, s, e):
    n = fa.get_reference_length(chrom); a, b = max(s, 0), min(e, n)
    x = np.zeros((e - s, 4), np.float32)
    x[a - s:b - s] = LUT[np.frombuffer(fa.fetch(chrom, a, b).upper().encode(), np.uint8)]
    return torch.from_numpy(x.T.copy())[None]                       # (1, 4, L)


def undo_squashed_scale(x, clip_soft):
    x = x.clone(); m = x > clip_soft
    if m.any():
        x[m] = (x[m] - clip_soft) ** 2 + clip_soft
    return (x + 1) ** (4 / 3) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["genes", "tiles"], required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=4096)
    a = ap.parse_args()
    from scooby.modeling import Scooby
    from borzoi_pytorch.config_borzoi import BorzoiConfig
    import glob, safetensors.torch as sft
    dev = torch.device("cuda")
    # fresh init + state dict: transformers>=4.5x from_pretrained leaves the non-persistent relative-position
    # buffers on the meta device; a normal __init__ computes them and the checkpoint matches exactly
    p = glob.glob(f"{os.environ['HF_HOME']}/hub/models--johahi--neurips-scooby/snapshots/*")[0]
    m = Scooby(BorzoiConfig.from_pretrained(p), cell_emb_dim=14, embedding_dim=1920, n_tracks=3,
               return_center_bins_only=True, disable_cache=True, use_transform_borzoi_emb=True)
    m.load_state_dict(sft.load_file(f"{p}/model.safetensors"), strict=True)
    m = m.to(dev).eval()
    emb = pd.read_parquet(f"{D}/embedding_no_val_genes_new.pq")
    cti = pd.read_parquet(f"{D}/celltype_fixed.pq").sort_values("celltype")
    CT = list(cti.celltype)
    dec = []                                                           # per cell type: W (n*3, 1920, 1), b (n*3)
    with torch.no_grad():
        for idx in cti.cellindex:
            e = torch.from_numpy(np.vstack(emb.iloc[idx]["embedding"].values)).float()[None].to(dev)
            w, b = m.forward_cell_embs_only(e)
            dec.append((w[0].half(), b[0].half()))
    print("cell types", [(c, d[1].shape[0] // 3) for c, d in zip(CT, dec)], flush=True)
    fa = pysam.FastaFile(FA)

    def seq_embs(chrom, ws):
        x = onehot(fa, chrom, ws - FLANK, ws + SW + FLANK).to(dev)
        xr = torch.flip(x, (1, 2))                                     # reverse complement (ACGT order)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return m.forward_seq_to_emb(x), m.forward_seq_to_emb(xr)   # (1, 1920, 6144) each

    def decode(ef, er, w, b, bins):
        """averaged fwd/RC outputs at `bins` (window coords): (n_cells, 3, len(bins)) on the squashed scale"""
        rb = NBIN - 1 - bins
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            of = F.softplus(F.conv1d(ef[:, :, bins], w, b))[0]          # (n*3, nb)
            orr = F.softplus(F.conv1d(er[:, :, rb], w, b))[0]
        of = of.float().view(-1, 3, len(bins)); orr = orr.float().view(-1, 3, len(bins))
        orr = orr[:, [1, 0, 2]]                                         # RC plus <-> minus
        return (of + orr) / 2

    t0 = time.time()
    if a.mode == "genes":
        G = pd.read_pickle(f"{SETS}/genes.pkl")
        ids = np.where(G.use.values)[0][a.shard::a.nshard]
        P = np.zeros((len(ids), len(CT)))
        for n, i in enumerate(ids):
            r = G.iloc[i]
            ef, er = seq_embs(r.Chromosome, int(r.Start))
            bins = torch.as_tensor(np.array(r.bins), device=dev)
            tr = 0 if r.Strand == "+" else 1
            for j, (w, b) in enumerate(dec):
                tot = 0.0
                for s in range(0, w.shape[0], a.chunk * 3):
                    o = decode(ef, er, w[s:s + a.chunk * 3], b[s:s + a.chunk * 3], bins)
                    tot += undo_squashed_scale(o[:, tr], 5).sum().item()
                P[n, j] = tot
            if n % 50 == 0:
                print(f"gene {n}/{len(ids)} {(time.time()-t0)/(n+1):.2f}s/gene", flush=True)
        np.savez(a.out, idx=ids, pred=P, celltypes=np.array(CT))
    else:
        T = pd.read_csv(f"{SETS}/scooby_tiles.tsv", sep="\t"); PK = pd.read_csv(f"{SETS}/peaks.tsv", sep="\t")
        tids = np.arange(len(T))[a.shard::a.nshard]
        rows, vals = [], []
        allbins = torch.arange(NBIN, device=dev)
        for n, ti in enumerate(tids):
            t = T.iloc[ti]; pk = PK[PK.scooby_tile == ti]
            if len(pk) == 0:
                continue
            ef, er = seq_embs(t.Chromosome, int(t.OutStart))
            prof = np.zeros((len(CT), NBIN))
            for j, (w, b) in enumerate(dec):
                acc = torch.zeros(NBIN, device=dev)
                for s in range(0, w.shape[0], a.chunk * 3):
                    acc += decode(ef, er, w[s:s + a.chunk * 3], b[s:s + a.chunk * 3], allbins)[:, 2].sum(0) * 20
                prof[j] = acc.cpu().numpy()
            for r in pk.itertuples():
                s0, e0 = r.Start - t.OutStart, r.End - t.OutStart
                bb = np.arange(s0 // 32, (e0 - 1) // 32 + 1)
                ov = np.minimum(bb * 32 + 32, e0) - np.maximum(bb * 32, s0)
                rows.append(r.pid); vals.append((prof[:, bb] * ov / 32).sum(1))
            if n % 20 == 0:
                print(f"tile {n}/{len(tids)} {(time.time()-t0)/(n+1):.2f}s/tile", flush=True)
        np.savez(a.out, pid=np.array(rows), pred=np.array(vals), celltypes=np.array(CT))
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
