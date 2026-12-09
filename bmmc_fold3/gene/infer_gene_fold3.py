"""Gene-count predictions of a single-dataset NeurIPSBMMC Bolero gene model (gene/runs) on Scooby's fold-3 test genes
(set S, restricted to genes whose Bolero gene window is also fold 3), for every clean pseudobulk, LoRA collapsed per state.
Inputs as in training (use_regions='borzoi_gene'): the 524,288-bp BorzoiGeneRegions window, reverse-complemented
(DNA and reference signal) for minus-strand genes; gene mask = 1 over [MaskStart, MaskEnd); output = gene_count head.
Conditioning as in infer_fold3.py: cell_emb = [p0 (mean whitelist embedding), pseudobulk embedding] -> cond_emb_module.
--signal none (DNA-only) or ref (log1p mean per 32-bp bin of --ref-bw; default = the shared p0 track).
Output npz: gene_idx (rows of scooby_bench/sets/genes.pkl), gene_id, pred (states x genes), names, celltype.
usage: infer_gene_fold3.py --run-dir gene/runs/NAME --signal none|ref --shard k --nshard n --out f.npz
"""
import os, sys, time, argparse, joblib, numpy as np, pandas as pd, torch, pyBigWig
sys.path.insert(0, "__BENCH_ROOT__/bench"); sys.path.insert(0, "__BENCH_ROOT__/bmmc_fold3")
from infer import Fasta, L
from infer_fold3 import load_model, SUB2CT, FASTA, PRE
B = "__BENCH_ROOT__"; SETS = os.environ.get("BENCH_SETS", f"{B}/scooby_bench/sets")       # BENCH_SETS=fold4/sets scores the other held-out fold
FOLD = os.environ.get("BENCH_FOLD", "3")
P0 = f"{B}/scooby_ref/refcheck/p0_bmmc_whitelist861.bw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--records", default=f"{B}/bmmc_fold3/records_clean.cov5000000.joblib")
    ap.add_argument("--signal", choices=["none", "ref"], default="none"); ap.add_argument("--ref-bw", default=P0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--out", required=True)
    ap.add_argument("--mem-frac", type=float, default=0, help="cap GPU memory (when sharing a GPU)")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    if a.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
    model, cfg = load_model(a.run_dir, "best", dev)
    R = joblib.load(a.records); E = R["meta_cell_emb"]; wl = R.get("ensemble_whitelist", list(E.index))
    p0 = E.loc[wl].values.mean(0)
    names = sorted(R["pseudobulk_records"]); sub = R["pseudobulk_annot"].loc[names, "subclass"].values
    keep = np.isin(sub, list(SUB2CT)); names = list(np.array(names)[keep]); ct = np.array([SUB2CT[s] for s in sub[keep]])
    cell = np.stack([np.r_[p0, R["pseudobulk_records"][n]["embedding"]] for n in names]).astype(np.float32)
    with torch.no_grad():
        emb = model.cond_emb_module(cell_emb=torch.tensor(cell).to(dev), cond_emb=None) if model.cond_emb_module is not None else torch.tensor(cell).to(dev)
        emb = emb.float()
    G = pd.read_pickle(f"{SETS}/genes.pkl"); RG = pd.read_csv(f"{SETS}/bolero_gene_regions.tsv", sep="\t").drop_duplicates("Name").set_index("Name")
    gi = np.where((G.set == "S").values & (G.bolero_fold.astype(str) == FOLD).values & G.gene_id.isin(RG.index).values)[0][a.shard::a.nshard]
    fa = Fasta(FASTA); bw = pyBigWig.open(a.ref_bw) if a.signal == "ref" else None
    X, Sg, M = [], [], []
    for i in gi:
        r = RG.loc[G.gene_id.iloc[i]]; s0, e0 = int(r.Start), int(r.End)
        x = fa.onehot(r.Chromosome, s0, e0).astype(np.float32)
        sg = np.log1p(np.nan_to_num(bw.values(r.Chromosome, s0, e0, numpy=True)).reshape(-1, 32).mean(1)).astype(np.float32) if bw is not None else None
        if r.Strand == "-":
            x = x[::-1, ::-1].copy(); sg = sg[::-1].copy() if sg is not None else None
        m = np.zeros(L, np.float32); m[int(r.MaskStart):int(r.MaskEnd)] = 1
        X.append(torch.from_numpy(x)); Sg.append(torch.from_numpy(sg) if sg is not None else None); M.append(torch.from_numpy(m))
    n, ng = len(names), len(gi); out = np.zeros((n, ng), np.float32)
    print(f"{ng} genes, {n} states, signal={a.signal}, inputs {time.time()-t0:.0f}s", flush=True)
    for j in range(n):
        with torch.no_grad():
            cm = model.collapse_lora(emb[j:j + 1])
        for b0 in range(0, ng, a.bs):
            idx = range(b0, min(b0 + a.bs, ng)); b = len(idx)
            x = torch.stack([X[i] for i in idx]).to(dev)
            mk = torch.stack([M[i] for i in idx]).to(dev)[:, None]
            s = torch.stack([Sg[i] for i in idx]).to(dev)[:, None] if bw is not None else None
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, gout = cm.forward_gene(x, gene_mask=mk, embedding=emb[j:j + 1].expand(b, -1), signal=s, crop=True)
            out[j, b0:b0 + b] = gout.float().reshape(b).cpu().numpy()
        del cm; torch.cuda.empty_cache()
        if j % 10 == 0:
            el = time.time() - t0; print(f"state {j+1}/{n} | {el/60:.1f} min | eta {el/(j+1)*(n-j-1)/60:.0f} min", flush=True)
    np.savez(a.out, gene_idx=gi, gene_id=G.gene_id.values[gi], pred=out, names=np.array(names), celltype=ct)
    print("done", a.out, f"{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
