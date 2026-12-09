"""Bolero ATAC predictions (Bolero10M+AP1 or Borzoi10M) for a slice of states on fixed 524,288-bp tiles: run_ap1_states.py
generalised to records with condition terms (states["cond"] = {term: (n, k)}) and to models without the AP-1 input
(states["ap1"] ignored when the checkpoint has no __shared_data__ encoder). Peak ids may be strings (coordinates).
Original note: Each state = (60-d cell input, AP-1 value); the AP-1 value enters the shared encoder as
__shared_data__ next to the genome one-hot, as in training (bolero paired_pseudobulk.take). LoRA collapsed per state.
--nosignal: DNA-only mode (no reference track), as the paper's stimulation predictions; otherwise
control_only/<D>.reference.bw, one value per 32-bp bin, log1p. Per peak: 32-bp bins weighted by bp overlap, then CPM
over the scored peaks per state.
"""
import sys, time, argparse, numpy as np, pandas as pd, torch, joblib, pyBigWig
sys.path.insert(0, "__BENCH_ROOT__/bench")
from infer import build_model, Fasta, GENOMES, L, CROP_BINS, ref_bins


def main():
    ap = argparse.ArgumentParser()
    for k in ("model-dir", "dataset-key", "genome", "fasta", "ref-bw", "tiles", "peaks", "states", "state-ids", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--nosignal", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model, ck = build_model(a.model_dir, dev)
    has_ap1 = "__shared_data__" in ck["dataset_shared_dims"]
    di = ck["dataset_order"].index(a.dataset_key)
    st = joblib.load(a.states)
    s0, s1 = map(int, a.state_ids.split(":")); s1 = min(s1, len(st["names"]))
    names = st["names"][s0:s1]; n = len(names)
    g = torch.zeros(n, len(GENOMES)); g[:, GENOMES.index(a.genome)] = 1
    ap1 = torch.tensor(np.asarray(st["ap1"][s0:s1], np.float32))[:, None]
    shared = {"__genome__": g.to(dev)}
    if has_ap1:
        shared["__shared_data__"] = ap1.to(dev)
    cond = None if st.get("cond") is None else {k: torch.tensor(np.asarray(v)[s0:s1], dtype=torch.float32).to(dev) for k, v in st["cond"].items()}
    with torch.no_grad():
        emb = model.cond_emb_module.forward_single_dataset(cell_emb=torch.tensor(st["cell"][s0:s1]).to(dev), cond_emb=cond,
                                                           shared_emb=shared, dataset_key=di).float()
    T = pd.read_csv(a.tiles, sep="\t"); PK = pd.read_csv(a.peaks, sep="\t")
    PK = PK.astype({"pid": str}).drop_duplicates("pid").sort_values("pid").reset_index(drop=True)
    fa, bw = Fasta(a.fasta), pyBigWig.open(a.ref_bw)
    X, S, W = [], [], []
    for ti, pk in PK.groupby("tile"):
        r = T.iloc[ti]; ws = int(r.Start)
        X.append(torch.from_numpy(fa.onehot(r.Chromosome, ws, ws + L)))
        S.append(torch.from_numpy(np.log1p(ref_bins(bw, r.Chromosome, ws, ws + L)).astype(np.float32)))
        os_ = ws + CROP_BINS * 32; ws_ = []
        for p in pk.itertuples():
            bb = np.arange((p.Start - os_) // 32, (p.End - 1 - os_) // 32 + 1)
            ov = np.minimum(os_ + bb * 32 + 32, p.End) - np.maximum(os_ + bb * 32, p.Start)
            ws_.append((p.Index, bb, ov / 32.0))
        W.append(ws_)
    nw = len(X); out = np.zeros((len(PK), n), np.float32)
    print(f"{a.dataset_key}: {nw} tiles, {len(PK)} peaks, states {s0}:{s1}, nosignal={a.nosignal}, ap1 input={has_ap1}, inputs ready in {time.time()-t0:.0f}s", flush=True)
    for j in range(n):
        with torch.no_grad():
            cm = model.collapse_lora(emb[j:j + 1])
        for b0 in range(0, nw, a.bs):
            idx = range(b0, min(b0 + a.bs, nw)); b = len(idx)
            x = torch.stack([X[i] for i in idx]).to(dev).float()
            s = None if a.nosignal else torch.stack([S[i] for i in idx]).to(dev)[:, None]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                y = cm(x, embedding=emb[j:j + 1].expand(b, -1), signal=s, crop=True).float()[:, 0].cpu().numpy()
            for k, i in enumerate(idx):
                for row, bb, w in W[i]:
                    out[row, j] = (y[k, bb] * w).sum()
        del cm; torch.cuda.empty_cache()
        if j % 10 == 0:
            el = time.time() - t0; print(f"state {j+1}/{n} | {el/60:.1f} min | eta {el/(j+1)*(n-j-1)/60:.0f} min", flush=True)
    raw = out.copy()
    out = out / out.sum(0, keepdims=True) * 1e6                      # CPM over the scored peaks, per state
    np.savez(a.out, gene_id=PK.pid.astype(str).values, names=np.array(names), pred=out, raw=raw, ap1=ap1.numpy()[:, 0])
    print("done", a.out, f"{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
