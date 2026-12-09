"""Bolero10M+AP1-Gene gene-count predictions (stim_rna/run_gene_states.py plus the AP-1 score): each state = (60-d cell
input, AP-1 value); AP-1 enters the shared encoder next to the genome one-hot, as in training.
--nosignal: DNA-only (no reference track), as the paper's stimulation predictions.
Original notes: gene-count predictions for a list of states on a list of gene regions, with the
conditional LoRA collapsed per state (validated in scooby_bench/test_collapse.py).

As in training (use_regions='borzoi_gene'): 524,288-bp BorzoiGeneRegions window, minus-strand genes reverse-
complemented (DNA and reference signal), gene mask over [MaskStart, MaskEnd); output ~ CPM of the pseudobulk.
Reference signal: the record's reference.bw (control_only for '<D>+Control'), one value per 32-bp bin, log1p.
"""
import os, sys, time, argparse, numpy as np, pandas as pd, torch, joblib, pyBigWig
sys.path.insert(0, "__BENCH_ROOT__/bench")
from infer import build_model, Fasta, GENOMES, L


def ref_bins_any(bw, chrom, s, e):
    return np.nan_to_num(bw.values(chrom, s, e, numpy=True)).reshape(-1, 32).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True); ap.add_argument("--dataset-key", required=True)
    ap.add_argument("--genome", required=True); ap.add_argument("--fasta", required=True)
    ap.add_argument("--ref-bw", required=True); ap.add_argument("--regions", required=True)
    ap.add_argument("--states", required=True); ap.add_argument("--state-ids", required=True, help="a:b")
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--out", required=True)
    ap.add_argument("--nosignal", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model, ck = build_model(a.model_dir, dev)
    di = ck["dataset_order"].index(a.dataset_key)
    st = joblib.load(a.states)
    s0, s1 = map(int, a.state_ids.split(":")); s1 = min(s1, len(st["names"]))
    names = st["names"][s0:s1]; n = len(names)
    g = torch.zeros(n, len(GENOMES)); g[:, GENOMES.index(a.genome)] = 1
    assert "__shared_data__" in ck["dataset_shared_dims"], "not a score model"
    ap1 = torch.tensor(np.asarray(st["ap1"][s0:s1], np.float32))[:, None]
    with torch.no_grad():
        emb = model.cond_emb_module.forward_single_dataset(cell_emb=torch.tensor(st["cell"][s0:s1]).to(dev), cond_emb=None,
                                                           shared_emb={"__genome__": g.to(dev), "__shared_data__": ap1.to(dev)},
                                                           dataset_key=di).float()
    W = pd.read_csv(a.regions, sep="\t")
    fa, bw = Fasta(a.fasta), pyBigWig.open(a.ref_bw)
    X, S, M = [], [], []
    for r in W.itertuples():
        x = fa.onehot(r.Chromosome, int(r.Start), int(r.Start) + L)
        s = ref_bins_any(bw, r.Chromosome, int(r.Start), int(r.Start) + L)
        if r.Strand == "-":
            x = x[::-1, ::-1].copy(); s = s[::-1].copy()
        X.append(torch.from_numpy(x)); S.append(torch.from_numpy(np.log1p(s).astype(np.float32)))
        M.append((int(r.MaskStart), int(r.MaskEnd)))
    nw = len(X); out = np.zeros((nw, n), np.float32)
    print(f"{a.dataset_key}: {nw} genes, states {s0}:{s1}, nosignal={a.nosignal}, inputs ready in {time.time()-t0:.0f}s", flush=True)
    for j in range(n):
        with torch.no_grad():
            cm = model.collapse_lora(emb[j:j + 1])
        for b0 in range(0, nw, a.bs):
            idx = range(b0, min(b0 + a.bs, nw)); b = len(idx)
            x = torch.stack([X[i] for i in idx]).to(dev).float()
            s = None if a.nosignal else torch.stack([S[i] for i in idx]).to(dev)[:, None]
            m = torch.zeros(b, 1, L, device=dev)
            for k, i in enumerate(idx):
                m[k, 0, M[i][0]:M[i][1]] = 1
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, go = cm.forward_gene(x, gene_mask=m, embedding=emb[j:j + 1].expand(b, -1), signal=s, crop=True)
            out[b0:b0 + b, j] = go.float().reshape(b).cpu().numpy()
        del cm; torch.cuda.empty_cache()
        el = time.time() - t0
        print(f"state {j+1}/{n} | {el/60:.1f} min | eta {el/(j+1)*(n-j-1)/60:.0f} min", flush=True)
    np.savez(a.out, gene_id=W.Name.values, names=np.array(names), pred=out, ap1=ap1.numpy()[:, 0])    # (genes, states)
    print("done", a.out, f"{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
