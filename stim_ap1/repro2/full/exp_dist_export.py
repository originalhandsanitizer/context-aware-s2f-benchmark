"""Cell-type distance matrices for the experimental setting (KA, Fear, MultipleSclerosis, EE, Stress; metacells, cell type,
group and control flag of the 742-pseudobulk benchmark, e from e_exp_compute.py), as dist_export.py does for the paper's
groups: Euclidean distance between cell-type centroids in the 30-d MultiVI embedding and the 768-d Bolero10M+AP1 e (AP-1 = 0).
One comparison per stimulated group against its matched control (KA2h -> PBS, EE* -> Ctrl, MS * -> Ctrl, X_Trap -> X_Neg,
Restraint+t -> Handling+t), over the cell types that have metacells on both sides. Three matrices per space: control vs
control, stimulated (rows) vs control (columns), stimulated vs stimulated.
sd = overall SD of the dataset's control metacells (all control groups and cell types pooled): sqrt of their total variance.
Writes JSON to argv[1]."""
import sys, json, re, numpy as np, matplotlib
from matplotlib import colormaps
FU = "__BENCH_ROOT__/stim_ap1/repro2/full"
DS = ["KA", "Fear", "MultipleSclerosis", "EE", "Stress"]
ORDER = ["CA1", "CA3", "DG", "SUBGlut", "ENTGlut", "PPPGlut", "CRGlut", "IMN", "CGEGaba", "MGEGaba", "Astrocytes", "Microglia", "Oligodendrocytes", "OtherNonN"]
D = lambda A, B: np.round(np.linalg.norm(A[:, None] - B[None], axis=-1), 3).tolist()


def matched(d, g):
    return g.replace("_Trap", "_Neg") if d == "Fear" else g.replace("Restraint", "Handling") if d == "Stress" else "PBS" if d == "KA" else "Ctrl"


def tkey(g):
    m = re.findall(r"\d+", g); return (int(m[0]) if m else 0, g)


out = {"cmap": [matplotlib.colors.to_hex(c) for c in colormaps["coolwarm"](np.linspace(0, 1, 256))], "ds": {}}
for d in DS:
    z = np.load(f"{FU}/e_exp_{d}.npz", allow_pickle=True)
    cls, grp, ctrl = z["cls"].astype(str), z["grp"].astype(str), z["is_ctrl"].astype(bool)
    X = {"embedding": z["emb"].astype(float), "e": z["e"].astype(float)}
    sd = {s: round(float(np.sqrt(((V[ctrl] - V[ctrl].mean(0)) ** 2).sum(1).mean())), 4) for s, V in X.items()}
    order = [k for k in ORDER if k in set(cls)] + sorted(k for k in set(cls) if k not in ORDER)
    stim = sorted({g for g in grp[~ctrl]}, key=tkey)
    if d == "MultipleSclerosis":
        stim = [g for g in ("Early", "Peak", "Late") if g in stim]
    groups = []
    for g in stim:
        c = matched(d, g); mc, ms = ctrl & (grp == c), ~ctrl & (grp == g)
        cells = [k for k in order if (mc & (cls == k)).any() and (ms & (cls == k)).any()]
        e = dict(g=g, ctrl=c, cells=cells, n=[[int((mc & (cls == k)).sum()), int((ms & (cls == k)).sum())] for k in cells])
        for s, V in X.items():
            if not cells:
                e[s] = None; continue
            a = np.array([V[mc & (cls == k)].mean(0) for k in cells]); b = np.array([V[ms & (cls == k)].mean(0) for k in cells])
            e[s] = [D(a, a), D(b, a), D(b, b)]
        groups.append(e)
        mx = {s: round(max(np.max(m) for m in e[s]) / sd[s], 2) if cells else None for s in X}
        print(d, g, "vs", c, len(cells), "cell types | max / sd", mx, flush=True)
    out["ds"][d] = {"groups": groups, "sd": sd}
    print(d, "overall SD of control metacells", sd, flush=True)
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"))
