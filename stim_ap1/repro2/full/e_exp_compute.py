"""Condition vector e for every metacell of the five activity datasets in the experimental setting (KA, Fear,
MultipleSclerosis, EE, Stress; metacells, cell class, group and control flag from stim_de/<D>_counts.npz, i.e. the
742-pseudobulk benchmark's metacells). Bolero10M+AP1, dataset key '<D>+Control', AP-1 held at 0 (no dial), genome mm10.
Cell input = [p0 | the metacell's 30-d MultiVI embedding]; p0 = the benchmark's background (mean embedding of 1,000
whitelist control metacells, seed 42, as stim_rna/prep.py). Writes full/e_exp_<D>.npz. Runs on a GPU.
"""
import sys, joblib, numpy as np, torch
sys.path.insert(0, "__BENCH_ROOT__/bench")
from infer import build_model, GENOMES
B = "__BENCH_ROOT__"; FU = f"{B}/stim_ap1/repro2/full"
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
MODELS = f"{B}/bolerodata/hf/models--arcinstitute--bolero-models/snapshots/47023a28a4fd647cbc4e99004bf76032dc15c9f6/BorzoiSignalMultiDS"
DS = ["KA", "Fear", "MultipleSclerosis", "EE", "Stress"]


def main():
    dev = torch.device("cuda"); model, ck = build_model(f"{MODELS}/Bolero10M+AP1", dev)
    for d in DS:
        di = ck["dataset_order"].index(f"{d}+Control")
        f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib"); E = f["meta_cell_emb"]
        fc = joblib.load(f"{SNAP}/pseudobulk/condition/control_only/{d}.pseudobulk_records_and_cond.cov5000000.joblib")
        wl = sorted(fc["ensemble_whitelist"])
        p0 = fc["meta_cell_emb"].loc[list(np.random.default_rng(42).choice(wl, min(1000, len(wl)), replace=False))].values.mean(0)
        z = np.load(f"{B}/stim_de/{d}_counts.npz", allow_pickle=True); m = z["metacells"]
        X = E.loc[m].values.astype(np.float32); n = len(X); out = []
        for s in range(0, n, 512):
            k = min(512, n - s); g = torch.zeros(k, len(GENOMES)); g[:, GENOMES.index("mm10")] = 1
            cell = torch.tensor(np.c_[np.repeat(p0[None], k, 0), X[s:s + k]], dtype=torch.float32).to(dev)
            with torch.no_grad():
                out.append(model.cond_emb_module.forward_single_dataset(cell_emb=cell, cond_emb=None, dataset_key=di,
                           shared_emb={"__genome__": g.to(dev), "__shared_data__": torch.zeros(k, 1).to(dev)}).float().cpu().numpy())
        e = np.vstack(out)
        np.savez_compressed(f"{FU}/e_exp_{d}.npz", metacells=m, cls=z["cls"], grp=z["grp"], is_ctrl=z["is_ctrl"], emb=X, e=e, p0=p0)
        print(d, "metacells", n, "e", e.shape, "| shared part constant:", bool(np.allclose(e[:, 512:], e[:1, 512:], atol=1e-5)), flush=True)
    print("E_EXP DONE")


if __name__ == "__main__":
    main()
