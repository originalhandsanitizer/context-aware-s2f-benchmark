"""The model's condition vector e (input of the LoRA hypernetwork) for the matching analyses (paper's setting; Fear, EE,
Stress; groups from spec_prep.py). Bolero10M+AP1, dataset key '<D>+Control' (no condition terms): e = [cell encoder of
(p0, embedding) | shared encoder of (genome one-hot, AP-1)].
Cell input of a set of metacells = (p0, mean of their 30-d MultiVI embeddings), as the pseudobulk records; p0 = the
background used for the paradigm's dial runs (states/spec.joblib). AP-1 = the paper's low (-AP-1) and high (+AP-1) value.
Saves, per paradigm: e of every metacell of each cell type's input pseudobulk (lo, hi); the same for group 1 and group 2
metacells; and for K random splits of each cell type's metacells (input, group 1, group 2) the e of each half (lo, hi).
Writes full/e_<P>.npz. Runs on a GPU (the model needs flash-attn to load).
"""
import sys, json, joblib, numpy as np, torch
sys.path.insert(0, "__BENCH_ROOT__/bench")
from infer import build_model, GENOMES
B = "__BENCH_ROOT__"; R2 = f"{B}/stim_ap1/repro2"; FU = f"{R2}/full"
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
MODELS = f"{B}/bolerodata/hf/models--arcinstitute--bolero-models/snapshots/47023a28a4fd647cbc4e99004bf76032dc15c9f6/BorzoiSignalMultiDS"
DIAL = {"Fear": (-1.5, 8), "EE": (-1.5, 5), "Stress": (-3, 1)}; K = 100


def main():
    dev = torch.device("cuda"); model, ck = build_model(f"{MODELS}/Bolero10M+AP1", dev)
    for p, (lo, hi) in DIAL.items():
        di = ck["dataset_order"].index(f"{p}+Control")
        G = json.load(open(f"{FU}/{p}/spec_groups.json")); ks = list(G)
        meta = joblib.load(f"{SNAP}/pseudobulk/metadata/{p}/pseudobulk_records_and_cond.cov5000000.joblib")
        E = meta["meta_cell_emb"]; rec = meta["pseudobulk_records"]
        p0 = joblib.load(f"{FU}/{p}/states/spec.joblib")["cell"][0, :-E.shape[1]]
        sets = {"input": {k: list(next(iter(rec[G[k]["input"]]["cluster_ids"].values()))) for k in ks},
                "group1": {k: G[k]["group1"] for k in ks}, "group2": {k: G[k]["group2"] for k in ks}}

        def enc(X, a):
            X = np.asarray(X, np.float32); n = len(X)
            g = torch.zeros(n, len(GENOMES)); g[:, GENOMES.index("mm10")] = 1
            cell = torch.tensor(np.c_[np.repeat(p0[None], n, 0), X], dtype=torch.float32).to(dev)
            with torch.no_grad():
                e = model.cond_emb_module.forward_single_dataset(cell_emb=cell, cond_emb=None, dataset_key=di,
                                                                 shared_emb={"__genome__": g.to(dev), "__shared_data__": torch.full((n, 1), float(a)).to(dev)})
            return e.float().cpu().numpy()
        out = dict(cells=np.array(ks), lo=lo, hi=hi)
        for s, M in sets.items():
            for k in ks:
                X = E.loc[M[k]].values
                out[f"{s}|{k}|meta_lo"] = enc(X, lo); out[f"{s}|{k}|meta_hi"] = enc(X, hi)
                out[f"{s}|{k}|pb_lo"] = enc(X.mean(0, keepdims=True), lo)[0]; out[f"{s}|{k}|pb_hi"] = enc(X.mean(0, keepdims=True), hi)[0]
                out[f"{s}|{k}|emb"] = X
            rng = np.random.default_rng(0); A, Bh = [], []
            for _ in range(K):
                a_, b_ = [], []
                for k in ks:
                    o = rng.permutation(len(M[k])); h = len(o) // 2; X = E.loc[M[k]].values
                    a_.append(X[o[:h]].mean(0)); b_.append(X[o[h:]].mean(0))
                A.append(a_); Bh.append(b_)
            A, Bh = np.array(A), np.array(Bh)                                     # (K, n, 30)
            out[f"{s}|split_emb_A"], out[f"{s}|split_emb_B"] = A, Bh
            for tag, a in (("lo", lo), ("hi", hi)):
                out[f"{s}|split_e_A_{tag}"] = enc(A.reshape(-1, A.shape[-1]), a).reshape(K, len(ks), -1)
                out[f"{s}|split_e_B_{tag}"] = enc(Bh.reshape(-1, Bh.shape[-1]), a).reshape(K, len(ks), -1)
        e_lo = np.stack([out[f"input|{k}|pb_lo"] for k in ks]); e_hi = np.stack([out[f"input|{k}|pb_hi"] for k in ks])
        d = e_hi - e_lo; nz = np.abs(d).max(0) > 1e-6
        print(p, "e dim", e_lo.shape[1], "| dims changed by AP-1:", int(nz.sum()), "at", np.where(nz)[0][[0, -1]] if nz.any() else None,
              "| AP-1 shift identical across cell types: max spread", float(np.abs(d - d[:1]).max()), flush=True)
        np.savez_compressed(f"{FU}/e_{p}.npz", **out)
    print("E DONE")


if __name__ == "__main__":
    main()
