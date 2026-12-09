"""Matching-game heatmaps in the paper's own setting, for every cell type of Fear, EE and Stress (Methods, Fig. 4b/c):
  Fear    input <CT>+24hr_Neg, AP-1 -1.5 vs +8;  GT <CT>+24hr_Trap vs <CT>+24hr_Neg metacells
  EE      input <CT>+Ctrl,      AP-1 -1.5 vs +5;  GT top vs bottom AP-1 tercile of <CT>+EE1h metacells
  Stress  input <CT>+Handling+45, AP-1 -3 vs +1;  GT top vs bottom AP-1 tercile of <CT>+Restraint+15 metacells
(metacell AP-1 = mean per-cell MA0478.2 deviation, as gt_groups.py). Cell types kept with >= 4 metacells per GT group.
Builds full/<P>/spec_groups.json, full/<P>/states/spec.joblib (each input at the paper's low and high AP-1) and
full/tasks_spec.txt (Bolero10M+AP1, DNA-only, on full/<P>/tiles.tsv and peaks.tsv).
"""
import re, json, joblib, numpy as np, pandas as pd, anndata as ad, importlib.util
B = "__BENCH_ROOT__"; R2 = f"{B}/stim_ap1/repro2"; FU = f"{R2}/full"
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
spec = importlib.util.spec_from_file_location("prep", f"{R2}/prep.py"); prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
DESIGN = {"Fear": ("24hr_Neg", "24hr_Trap", "group"), "EE": ("Ctrl", "EE1h", "tercile"), "Stress": ("Handling+45", "Restraint+15", "tercile")}
MIN_MC, CHUNK = 4, 4


def main():
    mu, sd = prep.pooled_scale()
    lines = open(f"{R2}/tasks.txt").read().splitlines(); tasks = []
    for p, (inp_g, stim_g, mode) in DESIGN.items():
        cfg = prep.P[p]; d = cfg["d"]; lo, hi = cfg["dial"]
        meta = joblib.load(f"{SNAP}/pseudobulk/metadata/{d}/pseudobulk_records_and_cond.cov5000000.joblib"); rec = meta["pseudobulk_records"]
        mcs = lambda n: list(next(iter(rec[n]["cluster_ids"].values())))
        m = ad.read_h5ad(f"{SNAP}/metacell/adata/metadata_and_coords/{d}.metacell.h5ad", backed="r")
        m2c = {k: np.asarray(v).astype(str) for k, v in m.uns["meta_cell_to_cells"].items()}
        a = ad.read_h5ad(f"{SNAP}/chromvar/cross_dataset/{d}.h5ad", backed="r")
        sc = pd.Series(np.asarray(a[:, "MA0478.2"].X).ravel(), index=a.obs_names)
        groups = {}
        for ct in sorted({n.split("+", 1)[0] for n in rec}):
            inp, st = f"{ct}+{inp_g}", f"{ct}+{stim_g}"
            if inp not in rec or st not in rec: continue
            if mode == "group":
                g1, g2 = mcs(st), mcs(inp)
            else:
                s = pd.Series({k: np.nanmean(sc.reindex(m2c[k]).values) for k in mcs(st)}).dropna().sort_values(); t = len(s) // 3
                g1, g2 = list(s.index[-t:]), list(s.index[:t])
            if min(len(g1), len(g2)) >= MIN_MC:
                groups[ct] = dict(input=inp, group1=g1, group2=g2)
        json.dump(groups, open(f"{FU}/{p}/spec_groups.json", "w"), indent=1)
        make, _ = prep.states(cfg, meta, joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib"),
                              joblib.load(f"{SNAP}/pseudobulk/condition/control_only/{d}.pseudobulk_records_and_cond.cov5000000.joblib"),
                              [g["input"] for g in groups.values()], mu, sd)
        names = [f"{g['input']}@{v:g}" for g in groups.values() for v in (lo, hi)]
        st = make(names, [v for _ in groups for v in (lo, hi)]); joblib.dump(st, f"{FU}/{p}/states/spec.joblib")
        tmpl = next(l for l in lines if f"/repro2/{p}/states/grid.joblib" in l and "--nosignal" in l)
        for s0 in range(0, len(names), CHUNK):
            c = tmpl.replace(f"{R2}/{p}/tiles.tsv", f"{FU}/{p}/tiles.tsv").replace(f"{R2}/{p}/peaks.tsv", f"{FU}/{p}/peaks.tsv")
            c = c.replace(f"{R2}/{p}/states/grid.joblib", f"{FU}/{p}/states/spec.joblib")
            c = re.sub(r"--state-ids \S+", f"--state-ids {s0}:{s0 + CHUNK}", c); c = re.sub(r"--out \S+", f"--out {FU}/{p}/out/spec_dna_{s0:03d}.npz", c)
            tasks.append(c)
        print(p, len(groups), "cell types:", ", ".join(f"{k} ({len(v['group1'])}/{len(v['group2'])})" for k, v in groups.items()), flush=True)
    open(f"{FU}/tasks_spec.txt", "w").write("\n".join(tasks) + "\n"); print(len(tasks), "tasks")


if __name__ == "__main__":
    main()
