"""Paper protocol, reproduced on the authors' own peaks (Fig. 4b/c, Extended Data Fig. 7d), plus ablations.

Per paradigm (the paper's five): the authors' public DESeq2 table (diff_analysis/<D>/...), its peaks above the
40th percentile of baseMean (60th for Stress), tiled genome-wide (524,288-bp windows, peaks fully inside the
523,264-bp output) -- not restricted to our training-fold tiles. Starting states = the authors' public
biological-grouping pseudobulks (standard/embedding/metadata_pseudobulk/<D>: one per cell type x group, e.g.
DG+24hr_Neg), i.e. the paper's "one control or early pseudobulk of the evaluated cell type". Mouse VIS has three
pseudobulks in the earlier age group (P8, P9, P11); each is run and their predictions are also averaged. The
stimulated group's pseudobulk (e.g. DG+24hr_Trap) is used only by the embedding-route arms.

Arms (states written here; '_ref' = reference track on, else DNA-only):
  grid       +AP1, controls, AP-1 at -3, -1.5, 0, 1, 3, 5, 8 (DNA-only)        paper arm = its low/high pair
  dial_ref   +AP1, controls, AP-1 at the paper's low and high (reference on)
  own        +AP1, controls at their own reconstructed AP-1 (both)            control side of meas / emb / ours
  meas       +AP1, controls, AP-1 at the stimulated pseudobulks' median score (both)
  emb        +AP1, stimulated pseudobulks, AP-1 held at the controls' median score (both)
  ours       +AP1, stimulated pseudobulks at their own score (both)
  borzoi     Borzoi10M (no AP-1 input), controls and stimulated pseudobulks (both)
Stress: the paper starts from the 45-min handling CA1 pseudobulk (grid, dial_ref); the other arms compare
restraint-15 CA1 with its matched handling-15 CA1 controls (the sample the authors' GT comes from).
Writes repro2/<P>/{peaks,tiles}.tsv, states, and repro2/tasks.txt.
"""
import os, json, glob, joblib, numpy as np, pandas as pd
B = "__BENCH_ROOT__"
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
MODELS = f"{B}/bolerodata/hf/models--arcinstitute--bolero-models/snapshots/47023a28a4fd647cbc4e99004bf76032dc15c9f6/BorzoiSignalMultiDS"
R2 = f"{B}/stim_ap1/repro2"
FA = {"mm10": "__BENCH_ROOT__/external/genome/mm10.fa", "hg38": "__BENCH_ROOT__/external/genome/hg38.fa"}
L, CROP, MARGIN = 524288, 16 * 32, 4096
GRID = [-3, -1.5, 0, 1, 3, 5, 8]
NC, NS = 4, 8
P = {"Fear":   dict(d="Fear", key="Fear+Control", genome="mm10", table="Fear/Fear_DG_ExpGroup_24hr_Neg_24hr_Trap", q=0.4, cut=0.5, dial=(-1.5, 8),
                    ctrl=["DG+24hr_Neg"], stim=["DG+24hr_Trap"]),
     "EE":     dict(d="EE", key="EE+Control", genome="mm10", table="EE/EE_CA1_EE1h_score_group_0_2", q=0.4, cut=0.5, dial=(-1.5, 5),
                    ctrl=["CA1+Ctrl"], stim=["CA1+EE1h"]),
     "Stress": dict(d="Stress", key="Stress+Control", genome="mm10", table="Stress/Stress_CA1_Restraint_15_score_group_0_2", q=0.6, cut=0.0, dial=(-3, 1),
                    ctrl=["CA1+Handling+15"], stim=["CA1+Restraint+15"], ctrl_paper=["CA1+Handling+45"]),
     "MouseVIS": dict(d="AIBSDev", key="AIBSDev", genome="mm10", table="AIBSDev/AIBSDev_L2_3_IT_CTX_Glut_age_group__25.5__31.5___33.5__35.5_", q=0.4, cut=0.5,
                      dial=(-1.5, 5), ctrl=[f"L2_3_IT_CTX_Glut+VIS+P{a}" for a in (8, 9, 11)], stim=["L2_3_IT_CTX_Glut+VIS+P14"]),
     "HumanV1":  dict(d="HumanBrainDev", key="HumanBrainDev", genome="hg38", table="HumanBrainDev/HumanBrainDev_EN-L2_3-IT_age_group_PreBirth_PostBirth", q=0.4, cut=0.5,
                      dial=(-1.5, 5), ctrl=["EN-L2_3-IT+Third_trimester"], stim=["EN-L2_3-IT+Infancy"])}
CMD = ("source {B}/bench/env.sh && $PY {B}/stim_ap1/repro2/run_states2.py --model-dir $MODELS/{model} --dataset-key {key} --genome {genome} "
       "--fasta {fa} --ref-bw {bw} --tiles {R2}/{p}/tiles.tsv --peaks {R2}/{p}/peaks.tsv --states {st} --state-ids {s0}:{s1} --bs ${{BS:-8}} {flag}--out {out}")


def chrom_sizes(fa):
    return {l.split()[0]: int(l.split()[1]) for l in open(fa + ".fai")}


def tiles_for(pk, sizes):
    """greedy: each window starts MARGIN + CROP before the first peak not yet placed, aligned to 32"""
    rows, assign = [], []
    for c, x in pk.groupby("Chromosome", sort=False):
        x = x.sort_values("Start"); i = 0; st = x.Start.values; en = x.End.values; ids = x.pid.values
        while i < len(x):
            ws = max(0, min(st[i] - CROP - MARGIN, sizes[c] - L)); ws -= ws % 32
            lo, hi = ws + CROP, ws + L - CROP
            j = i
            while j < len(x) and en[j] <= hi:
                if st[j] >= lo: assign.append((len(rows), ids[j], c, st[j], en[j]))
                j += 1
            rows.append((c, ws, ws + L)); i = max(j, i + 1)
    T = pd.DataFrame(rows, columns=["Chromosome", "Start", "End"])
    A = pd.DataFrame(assign, columns=["tile", "pid", "Chromosome", "Start", "End"])
    return T, A


def pooled_scale():
    recs = sorted({k.split("+")[0] if k.endswith("+Control") else k for k in json.load(open(f"{MODELS}/Bolero10M+AP1/config.json"))["dataset_records"]})
    act = ["KA", "EE", "Fear", "Stress", "MultipleSclerosis"]
    v = np.concatenate([(t[t.control_only] if r in act else t).ap1_cross_mean.values
                        for r in recs for t in [pd.read_csv(f"{B}/stim_ap1/raw/{r}.tsv", sep="\t", index_col=0)]])
    return v.mean(), v.std()


def ap1_raw(d, rec, names):
    """mean per-cell cross-dataset MA0478.2 deviation over each pseudobulk's cells (as ap1_raw.py)"""
    import anndata as ad
    m = ad.read_h5ad(f"{SNAP}/metacell/adata/metadata_and_coords/{d}.metacell.h5ad", backed="r")
    m2c = {k: np.asarray(v).astype(str) for k, v in m.uns["meta_cell_to_cells"].items()}
    a = ad.read_h5ad(f"{SNAP}/chromvar/cross_dataset/{d}.h5ad", backed="r")
    sc = pd.Series(np.asarray(a[:, "MA0478.2"].X).ravel(), index=a.obs_names)
    return pd.Series({n: np.nanmean(sc.reindex(np.concatenate([m2c[x] for x in next(iter(rec["pseudobulk_records"][n]["cluster_ids"].values()))])).values)
                      for n in names})


def states(cfg, rec, full, ctrl_only, names, mu, sd):
    """rec = metadata (biological-grouping) pseudobulks; p0 = the background the training record used"""
    d = cfg["d"]
    if ctrl_only is not None:                                     # '<D>+Control': p0 from the control whitelist (stim_rna/prep.py)
        wl = sorted(ctrl_only["ensemble_whitelist"])
        p0 = ctrl_only["meta_cell_emb"].loc[list(np.random.default_rng(42).choice(wl, min(1000, len(wl)), replace=False))].values.mean(0)
    else:                                                         # full record: p0 = tutorial 05 background (bench/prep_hippo.py)
        pre = next(iter(next(iter(full["pseudobulk_records"].values()))["cluster_ids"]))
        mcs = sorted({m for r in full["pseudobulk_records"].values() for m in r["cluster_ids"][pre]})
        p0 = full["meta_cell_emb"].loc[list(np.random.default_rng(42).choice(mcs, min(1000, len(mcs)), replace=False))].values.mean(0)
    z = (ap1_raw(d, rec, sorted(set(names))) - mu) / sd
    pid2cond = {p: c for c, ps in rec["condition_to_related_pseudobulk"].items() for p in ps} if ctrl_only is None else {}   # +Control encoders have no condition terms

    def make(names, ap1):
        cell = np.stack([np.concatenate([p0, rec["pseudobulk_records"][n.split("@")[0]]["embedding"]]) for n in names]).astype(np.float32)
        out = dict(names=names, cell=cell, ap1=np.asarray(ap1, np.float32))
        if pid2cond:
            terms = rec["condition_terms"]
            out["cond"] = {t: np.stack([np.asarray(terms[pid2cond[n.split("@")[0]]][t], np.float32).reshape(-1) for n in names]) for t in rec["condition_emb"]}
        return out
    return make, z


def main():
    mu, sd = pooled_scale()
    tasks, summary = [], []
    for p, cfg in P.items():
        os.makedirs(f"{R2}/{p}/states", exist_ok=True); os.makedirs(f"{R2}/{p}/out", exist_ok=True)
        d = cfg["d"]
        t = pd.read_feather(f"{SNAP}/diff_analysis/{cfg['table']}.feather")
        t = t[t.baseMean > t.baseMean.quantile(cfg["q"])].copy()
        xy = t.gene.astype(str).str.extract(r"(?P<Chromosome>[^:]+):(?P<Start>\d+)-(?P<End>\d+)")
        pk = pd.DataFrame({"pid": t.gene.astype(str).values, "Chromosome": xy.Chromosome.values,
                           "Start": xy.Start.astype(int).values, "End": xy.End.astype(int).values})
        T, A = tiles_for(pk, chrom_sizes(FA[cfg["genome"]]))
        T.to_csv(f"{R2}/{p}/tiles.tsv", sep="\t", index=False); A.to_csv(f"{R2}/{p}/peaks.tsv", sep="\t", index=False)
        rec = joblib.load(f"{SNAP}/pseudobulk/metadata/{d}/pseudobulk_records_and_cond.cov5000000.joblib")   # biological-grouping pseudobulks
        full = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
        co_path = f"{SNAP}/pseudobulk/condition/control_only/{d}.pseudobulk_records_and_cond.cov5000000.joblib"
        ctrl_only = joblib.load(co_path) if os.path.exists(co_path) else None
        ctrl, stim = cfg["ctrl"], cfg["stim"]; ctrl_paper = cfg.get("ctrl_paper", ctrl)
        make, z = states(cfg, rec, full, ctrl_only, ctrl + stim + ctrl_paper, mu, sd)
        zc, zs = float(np.median(z.loc[ctrl])), float(np.median(z.loc[stim]))
        lo, hi = cfg["dial"]
        arms = {"grid": (make([f"{c}@{v:g}" for v in GRID for c in ctrl_paper], [v for v in GRID for _ in ctrl_paper]), [False], "Bolero10M+AP1"),
                "dial_ref": (make([f"{c}@{v:g}" for v in (lo, hi) for c in ctrl_paper], [v for v in (lo, hi) for _ in ctrl_paper]), [True], "Bolero10M+AP1"),
                "own": (make([f"{c}@own" for c in ctrl], z.loc[ctrl].values), [False, True], "Bolero10M+AP1"),
                "meas": (make([f"{c}@stim" for c in ctrl], [zs] * len(ctrl)), [False, True], "Bolero10M+AP1"),
                "emb": (make([f"{s}@ctrl" for s in stim], [zc] * len(stim)), [False, True], "Bolero10M+AP1"),
                "ours": (make([f"{s}@own" for s in stim], z.loc[stim].values), [False, True], "Bolero10M+AP1"),
                "borzoi": (make([f"{c}@none" for c in ctrl + stim], [0.0] * (len(ctrl) + len(stim))), [False, True], "Borzoi10M")}
        bw = f"$SNAP/reference_bigwig/control_only/{d}.reference.bw" if ctrl_only is not None else \
             glob.glob(f"{SNAP}/**/{d}/reference.bw", recursive=True)[0].replace(SNAP, "$SNAP")
        for arm, (st, refs, model) in arms.items():
            path = f"{R2}/{p}/states/{arm}.joblib"; joblib.dump(st, path)
            for ref in refs:
                for s0 in range(0, len(st["names"]), 32):
                    out = f"{R2}/{p}/out/{arm}_{'ref' if ref else 'dna'}_{s0}.npz"
                    tasks.append(CMD.format(B=B, R2=R2, p=p, model=model, key=cfg["key"], genome=cfg["genome"], fa=FA[cfg["genome"]], bw=bw,
                                            st=path, s0=s0, s1=s0 + 32, flag="" if ref else "--nosignal ", out=out))
        json.dump(dict(ctrl=ctrl, ctrl_paper=ctrl_paper, stim=stim, ap1_ctrl_median=zc, ap1_stim_median=zs), open(f"{R2}/{p}/design.json", "w"), indent=1)
        summary.append(dict(paradigm=p, table_peaks_kept=len(pk), peaks_in_tiles=A.pid.nunique(), tiles=len(T), ctrl=len(ctrl), stim=len(stim),
                            ap1_ctrl=round(zc, 2), ap1_stim=round(zs, 2), states=sum(len(s["names"]) * len(r) for s, r, _ in arms.values())))
    open(f"{R2}/tasks.txt", "w").write("\n".join(tasks) + "\n")
    print(pd.DataFrame(summary).to_string(index=False)); print(len(tasks), "tasks")


if __name__ == "__main__":
    main()
