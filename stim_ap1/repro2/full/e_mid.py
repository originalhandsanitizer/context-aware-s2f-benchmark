"""Shared segment of e (dims 512-767) at AP-1 = 0 for Fear, EE and Stress (the cell segment does not depend on AP-1, so
e at AP-1 = 0 = [cell segment from e_compute.py | this]). Appends 'shared_mid' to full/e_<P>.npz."""
import sys, joblib, numpy as np, torch
sys.path.insert(0, "__BENCH_ROOT__/bench")
from infer import build_model, GENOMES
import e_compute as C
dev = torch.device("cuda"); model, ck = build_model(f"{C.MODELS}/Bolero10M+AP1", dev)
for p in C.DIAL:
    di = ck["dataset_order"].index(f"{p}+Control"); z = dict(np.load(f"{C.FU}/e_{p}.npz", allow_pickle=True))
    k = str(z["cells"][0]); X = z[f"input|{k}|emb"][:2]; p0 = joblib.load(f"{C.FU}/{p}/states/spec.joblib")["cell"][0, :-X.shape[1]]
    g = torch.zeros(2, len(GENOMES)); g[:, GENOMES.index("mm10")] = 1
    cell = torch.tensor(np.c_[np.repeat(p0[None], 2, 0), X], dtype=torch.float32).to(dev)
    with torch.no_grad():
        e = model.cond_emb_module.forward_single_dataset(cell_emb=cell, cond_emb=None, dataset_key=di,
                                                         shared_emb={"__genome__": g.to(dev), "__shared_data__": torch.zeros(2, 1).to(dev)}).float().cpu().numpy()
    assert np.allclose(e[0, :512], z[f"input|{k}|meta_lo"][0, :512], atol=1e-5)
    z["shared_mid"] = e[0, 512:]; np.savez_compressed(f"{C.FU}/e_{p}.npz", **z); print(p, "shared segment at AP-1 = 0 saved", flush=True)
print("MID DONE")
