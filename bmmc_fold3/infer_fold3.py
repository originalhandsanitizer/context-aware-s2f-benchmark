"""ATAC predictions of a single-dataset NeurIPSBMMC Bolero (bmmc_fold3 runs) on Scooby's fold-3 test peaks (set S),
for every clean pseudobulk, LoRA collapsed per state.

Conditioning exactly as in training (EnsemblePairedPseudobulker + BorzoiLoRATrainer._model_forward_pass_paired):
  cell_emb = [p0 embedding, pseudobulk embedding] (30 + 30), p0 = mean embedding of the whitelist metacells
  (the trainer draws min(1000, n) = all of them); cond = model.cond_emb_module(cell_emb)
Signal: --signal none (DNA-only; the path taken on the 20% no-signal training steps) or ref (log1p of the reference
track, one value per 32-bp bin; secondary).
Output npz (same layout as scooby_bench/out/bolero_atac_*.npz): peak_id, pred_bin (states x peaks), names, celltype.

usage: infer_fold3.py --run-dir <runs/NAME> --ckpt {best,epochN} --shard k --nshard n --out f.npz [--signal none]
"""
import os, sys, json, time, argparse, joblib, numpy as np, pandas as pd, torch, pyBigWig
sys.path.insert(0, "__BENCH_ROOT__/bench")
from infer import Fasta, L, CROP_BINS

B = "__BENCH_ROOT__"; SETS = os.environ.get("BENCH_SETS", f"{B}/scooby_bench/sets")       # BENCH_SETS=fold4/sets scores the other held-out fold
FASTA = "__BENCH_ROOT__/ref_ucsc/hg38.fa"
REF = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87/reference_bigwig/NeurIPSBMMC/reference.bw"
PRE = "NeurIPSBMMC.MetaCell"
SUB2CT = {"B1_B": "B1 B", "CD14__Mono": "CD14+ Mono", "CD16__Mono": "CD16+ Mono", "CD4__T_activated": "CD4+ T activated",
          "CD4__T_naive": "CD4+ T naive", "CD8__T_activated": "CD8+ T activated", "CD8__T_naive": "CD8+ T naive",
          "Early_Lymphoid": "Early Lymphoid", "Erythroblast": "Erythroblast", "G_M_prog": "G/M prog", "HSC": "HSC", "ILC": "ILC",
          "MK_E_prog": "MK/E prog", "NK": "NK", "Naive_CD20__B": "Naive CD20+ B", "Normoblast": "Normoblast", "Plasma": "Plasma",
          "Proerythroblast": "Proerythroblast", "Transitional_B": "Transitional B", "cDC2": "cDC2", "pDC": "pDC"}


def load_model(run_dir, ckpt, dev):
    from bolero.tl.model.borzoi.model_lora import BorzoiLoRA
    import glob, os
    cfgp = glob.glob(f"{run_dir}/model/*.config.json") + glob.glob(f"{run_dir}/*.config.json")
    cfg = json.load(open(cfgp[0]))
    model = BorzoiLoRA.create_from_config(cfg); model.convert_to_lora()
    if ckpt == "best":
        p = (glob.glob(f"{run_dir}/model/*.best_checkpoint.pt") + glob.glob(f"{run_dir}/*.best_checkpoint.pt"))[0]
        sd = torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
    else:
        e = int(ckpt.replace("epoch", ""))
        p = sorted(glob.glob(f"{run_dir}/**/*epoch*{e}*.pt", recursive=True))
        p = [q for q in p if "best" not in q][0]
        sd = torch.load(p, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
    model.load_state_dict(sd, strict=True)
    print("loaded", p, flush=True)
    return model.to(dev).eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--ckpt", default="best")
    ap.add_argument("--records", required=True); ap.add_argument("--signal", choices=["none", "ref"], default="none")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--out", required=True)
    ap.add_argument("--ref-bw", default=REF, help="bigwig used as the reference signal with --signal ref")
    ap.add_argument("--mem-frac", type=float, default=0, help="cap this process to a fraction of GPU memory (sharing a GPU with training)")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    if a.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, 0)
    model, cfg = load_model(a.run_dir, a.ckpt, dev)
    R = joblib.load(a.records); E = R["meta_cell_emb"]; wl = R.get("ensemble_whitelist", list(E.index))
    p0 = E.loc[wl].values.mean(0)
    names = sorted(R["pseudobulk_records"]); sub = R["pseudobulk_annot"].loc[names, "subclass"].values
    keep = np.isin(sub, list(SUB2CT)); names = list(np.array(names)[keep]); ct = np.array([SUB2CT[s] for s in sub[keep]])
    cell = np.stack([np.r_[p0, R["pseudobulk_records"][n]["embedding"]] for n in names]).astype(np.float32)
    with torch.no_grad():
        emb = model.cond_emb_module(cell_emb=torch.tensor(cell).to(dev), cond_emb=None) if model.cond_emb_module is not None else torch.tensor(cell).to(dev)
        emb = emb.float()
    PK = pd.read_csv(f"{SETS}/peaks.tsv", sep="\t"); S = set(PK.pid[PK.set == "S"])
    W = pd.read_csv(f"{SETS}/bolero_tiles.tsv", sep="\t"); PI = pd.read_csv(f"{SETS}/bolero_peaks_infer.tsv", sep="\t")
    PI = PI[PI.pid.isin(S)]; W = W[W.index.isin(PI.tile)].iloc[a.shard::a.nshard]
    fa = Fasta(FASTA); bw = pyBigWig.open(a.ref_bw) if a.signal == "ref" else None
    X, Sg, peaks = [], [], []
    for r in W.itertuples():
        X.append(torch.from_numpy(fa.onehot(r.Chromosome, int(r.Start), int(r.Start) + L)))
        if bw is not None:
            s = np.nan_to_num(bw.values(r.Chromosome, int(r.Start), int(r.Start) + L, numpy=True)).reshape(-1, 32).mean(1)
            Sg.append(torch.from_numpy(np.log1p(s).astype(np.float32)))
        pk = PI[PI.tile == r.Index]; os_ = int(r.Start) + CROP_BINS * 32; ws = []
        for p in pk.itertuples():
            bb = np.arange((p.Start - os_) // 32, (p.End - 1 - os_) // 32 + 1)
            ov = np.minimum(os_ + bb * 32 + 32, p.End) - np.maximum(os_ + bb * 32, p.Start)
            ws.append((p.pid, bb, ov / 32.0))
        peaks.append(ws)
    pids = np.array([p for ws in peaks for p, _, _ in ws]); nw = len(X); n = len(names)
    out = np.zeros((n, len(pids)), np.float32)
    print(f"{nw} tiles, {len(pids)} peaks, {n} states, signal={a.signal}, inputs {time.time()-t0:.0f}s", flush=True)
    for j in range(n):
        with torch.no_grad():
            cm = model.collapse_lora(emb[j:j + 1])
        col = 0
        for b0 in range(0, nw, a.bs):
            idx = range(b0, min(b0 + a.bs, nw)); b = len(idx)
            x = torch.stack([X[i] for i in idx]).to(dev).float()
            s = torch.stack([Sg[i] for i in idx]).to(dev)[:, None] if bw is not None else None
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                y = cm(x, embedding=emb[j:j + 1].expand(b, -1), signal=s, crop=True).float()[:, 0].cpu().numpy()
            for k, i in enumerate(idx):
                for _, bb, w in peaks[i]:
                    out[j, col] = (y[k, bb] * w).sum(); col += 1
        del cm; torch.cuda.empty_cache()
        if j % 10 == 0:
            el = time.time() - t0; print(f"state {j+1}/{n} | {el/60:.1f} min | eta {el/(j+1)*(n-j-1)/60:.0f} min", flush=True)
    np.savez(a.out, peak_id=pids, pred_bin=out, names=np.array(names), celltype=ct)
    print(f"max GPU memory allocated {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
    print("done", a.out, f"{(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
