"""Bolero predictions with the conditional LoRA collapsed per state (model.collapse_lora(e)).

Collapsing merges the state's LoRA updates into plain weights, so one state can be run on a batch of
different windows; test_collapse.py: outputs match the per-sample LoRA forward to bf16 precision
(gene counts within 1%, ATAC r = 0.999996) at 29 vs 65 ms per window on an H100.

  --mode gene  Borzoi10M-Gene on Bolero's own gene regions (BorzoiGeneRegions; minus-strand genes
               reverse-complemented, DNA and reference signal; gene mask over [MaskStart, MaskEnd))
               -> gene_count_output_head, ~ CPM of the pseudobulk
  --mode atac  Borzoi10M on 524,288-bp tiles (sets/bolero_tiles.tsv) -> 16,352 x 32-bp bins; per peak,
               bins weighted by bp overlap (bench/infer.py)
Reference signal: NeurIPSBMMC reference.bw, one value per 32-bp bin, log1p (bench/infer.py 'bin' mode).
"""
import os, sys, time, argparse, numpy as np, pandas as pd, torch, joblib, pyBigWig
sys.path.insert(0, "__BENCH_ROOT__/bench")
from infer import build_model, Fasta, GENOMES, L, CROP_BINS

R = "__BENCH_ROOT__"
SETS = os.environ.get("BENCH_SETS", f"{R}/scooby_bench/sets")       # BENCH_SETS=fold4/sets scores the other held-out fold


def ref_bins_any(bw, chrom, s, e):
    return np.nan_to_num(bw.values(chrom, s, e, numpy=True)).reshape(-1, 32).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gene", "atac"], required=True)
    ap.add_argument("--model-dir", required=True); ap.add_argument("--ref-bw", required=True)
    ap.add_argument("--fasta", required=True); ap.add_argument("--states", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--out", required=True)
    ap.add_argument("--signal", choices=["bin", "none"], default="bin", help="none = DNA-only mode (no reference signal)")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model, ck = build_model(a.model_dir, dev)
    di = ck["dataset_order"].index("NeurIPSBMMC")
    st = joblib.load(a.states); n = len(st["names"])
    g = torch.zeros(n, len(GENOMES)); g[:, GENOMES.index("hg38")] = 1
    with torch.no_grad():
        emb = model.cond_emb_module.forward_single_dataset(cell_emb=torch.tensor(st["cell"]).to(dev), cond_emb=None,
                                                           shared_emb={"__genome__": g.to(dev)}, dataset_key=di).float()
    fa, bw = Fasta(a.fasta), pyBigWig.open(a.ref_bw)

    # ---- inputs for this shard, kept on the CPU
    if a.mode == "gene":
        W = pd.read_csv(f"{SETS}/bolero_gene_regions.tsv", sep="\t")
    else:
        W = pd.read_csv(f"{SETS}/bolero_tiles.tsv", sep="\t")
        PK = pd.read_csv(f"{SETS}/bolero_peaks_infer.tsv", sep="\t")
        W = W[W.index.isin(PK.tile)]
    W = W.iloc[a.shard::a.nshard]
    X, S, M, peaks = [], [], [], []
    for r in W.itertuples():
        x = fa.onehot(r.Chromosome, int(r.Start), int(r.Start) + L)
        s = ref_bins_any(bw, r.Chromosome, int(r.Start), int(r.Start) + L)
        if a.mode == "gene":
            if r.Strand == "-":
                x = x[::-1, ::-1].copy(); s = s[::-1].copy()
            M.append((int(r.MaskStart), int(r.MaskEnd)))
        else:
            pk = PK[PK.tile == r.Index]; os_ = int(r.Start) + CROP_BINS * 32; ws = []
            for p in pk.itertuples():
                bb = np.arange((p.Start - os_) // 32, (p.End - 1 - os_) // 32 + 1)
                ov = np.minimum(os_ + bb * 32 + 32, p.End) - np.maximum(os_ + bb * 32, p.Start)
                ws.append((p.pid, bb, ov / 32.0))
            peaks.append(ws)
        X.append(torch.from_numpy(x)); S.append(torch.from_numpy(np.log1p(s).astype(np.float32)))
    nw = len(X)
    pids = np.array([p for ws in peaks for p, _, _ in ws]) if a.mode == "atac" else None
    out = np.zeros((n, nw if a.mode == "gene" else len(pids)), np.float32)
    print(f"{a.mode}: {nw} windows, {n} states, inputs ready in {time.time()-t0:.0f}s", flush=True)

    for j in range(n):
        with torch.no_grad():
            cm = model.collapse_lora(emb[j:j + 1])
        col = 0
        for b0 in range(0, nw, a.bs):
            idx = range(b0, min(b0 + a.bs, nw)); b = len(idx)
            x = torch.stack([X[i] for i in idx]).to(dev).float()
            s = torch.stack([S[i] for i in idx]).to(dev)[:, None] if a.signal == "bin" else None
            e = emb[j:j + 1].expand(b, -1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if a.mode == "gene":
                    m = torch.zeros(b, 1, L, device=dev)
                    for k, i in enumerate(idx):
                        m[k, 0, M[i][0]:M[i][1]] = 1
                    _, go = cm.forward_gene(x, gene_mask=m, embedding=e, signal=s, crop=True)
                    out[j, b0:b0 + b] = go.float().reshape(b).cpu().numpy()
                else:
                    y = cm(x, embedding=e, signal=s, crop=True).float()[:, 0].cpu().numpy()
                    for k, i in enumerate(idx):
                        for _, bb, w in peaks[i]:
                            out[j, col] = (y[k, bb] * w).sum(); col += 1
        del cm; torch.cuda.empty_cache()
        if j % 10 == 0:
            el = time.time() - t0
            print(f"state {j+1}/{n} | {el/60:.1f} min | eta {el/(j+1)*(n-j-1)/60:.0f} min", flush=True)
    meta = dict(names=np.array(st["names"]), celltype=np.array(st["celltype"]))
    if a.mode == "gene":
        np.savez(a.out, gene_id=W.Name.values, pred=out.T, **meta)       # (genes, states)
    else:
        np.savez(a.out, peak_id=pids, pred_bin=out, **meta)              # (states, peaks)
    print("done", a.out, f"{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
