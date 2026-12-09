"""Coordinates for the interactive before/after page (paper's groups, spec_groups.json), three sections per dataset:
  embedding  30-d MultiVI embedding of the input, group 1 and group 2 metacells; PCA fit on all three
  e          Bolero10M+AP1 condition vector e of the same metacells at AP-1 = 0 (e_<P>.npz from e_compute.py / e_mid.py)
  dial       e of the input metacells at AP-1 = 0, and at the paper's high (stands for group 1) and low (group 2) AP-1
'e' and 'dial' share one projection per dataset: plain PCA (PC1, PC2) of the full 768-d e, fit on every point of both
sections (input, group 1, group 2 at AP-1 = 0; input at the paper's high and low AP-1).
Writes JSON to argv[1]."""
import sys, json, joblib, numpy as np
import score as S
ORDER = ["CA1", "CA3", "DG", "SUBGlut", "ENTGlut", "PPPGlut", "CGEGaba", "MGEGaba", "Astrocytes", "Microglia", "Oligodendrocytes", "OtherNonN"]
C = 512
R = lambda Y: np.round(np.asarray(Y, float), 3).tolist()
out = {"embedding": {}, "e": {}, "dial": {}}
for p in ("Fear", "EE", "Stress"):
    G = json.load(open(f"{S.FU}/{p}/spec_groups.json")); ks = [k for k in ORDER if k in G] + sorted(k for k in G if k not in ORDER)
    meta = joblib.load(f"{S.SNAP}/pseudobulk/metadata/{p}/pseudobulk_records_and_cond.cov5000000.joblib")
    E = meta["meta_cell_emb"]; rec = meta["pseudobulk_records"]
    M = {k: dict(input=list(next(iter(rec[G[k]["input"]]["cluster_ids"].values()))), group1=G[k]["group1"], group2=G[k]["group2"]) for k in ks}
    X = E.loc[sorted({m for k in ks for v in M[k].values() for m in v})].values.astype(float); mu = X.mean(0)
    _, sv, Vt = np.linalg.svd(X - mu, full_matrices=False); ve = sv ** 2 / (sv ** 2).sum()
    pc = lambda ids: R((E.loc[ids].values.astype(float) - mu) @ Vt[:2].T)
    out["embedding"][p] = dict(cells=ks, ve=[round(float(v), 3) for v in ve[:2]], pts={k: {g: pc(v) for g, v in M[k].items()} for k in ks})
    # e at AP-1 = 0 and at the paper's dial values
    z = np.load(f"{S.FU}/e_{p}.npz", allow_pickle=True); sm = z["shared_mid"].astype(float)
    assert list(z["cells"]) == list(G), p
    at0 = lambda Y: np.c_[Y[:, :C], np.repeat(sm[None], len(Y), 0)]
    E0 = {k: {s: at0(z[f"{s}|{k}|meta_lo"].astype(float)) for s in ("input", "group1", "group2")} for k in ks}
    Ehi = {k: z[f"input|{k}|meta_hi"].astype(float) for k in ks}; Elo = {k: z[f"input|{k}|meta_lo"].astype(float) for k in ks}
    # plain PCA of the full 768-d e, fit on every point of the two e sections (AP-1 = 0 for input, group 1, group 2;
    # input at the paper's high and low AP-1)
    Xe = np.vstack([E0[k][s] for k in ks for s in E0[k]] + [Ehi[k] for k in ks] + [Elo[k] for k in ks]); me = Xe.mean(0)
    _, sv, Ve = np.linalg.svd(Xe - me, full_matrices=False); vee = sv ** 2 / (sv ** 2).sum()
    d = np.vstack([Ehi[k] - Elo[k] for k in ks]).mean(0); dh = d / np.linalg.norm(d)
    pe = lambda Y: R((Y - me) @ Ve[:2].T)
    print(p, "PCA of e: var", np.round(vee[:3], 3), "| AP-1 direction loading on PC1, PC2:", np.round(Ve[:2] @ dh, 3), flush=True)
    ev = [round(float(v), 3) for v in vee[:2]]
    out["e"][p] = dict(cells=ks, ve=ev, pts={k: {s: pe(E0[k][s]) for s in E0[k]} for k in ks})
    ld = Ve[:20] @ dh; j = int(np.argmax(np.abs(ld)))
    out["dial"][p] = dict(cells=ks, ve=ev, lo=float(z["lo"]), hi=float(z["hi"]), apc=j + 1, aload=round(float(abs(ld[j])), 2),
                          avar=round(float(vee[j]), 3), a12=[round(float(abs(v)), 3) for v in ld[:2]], shift=round(float(np.linalg.norm(d)), 1),
                          pts={k: dict(input=pe(E0[k]["input"]), group1=pe(Ehi[k]), group2=pe(Elo[k])) for k in ks})
    print(p, "AP-1 shift |de| =", round(float(np.linalg.norm(d)), 2), flush=True)
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"))
