"""Held-out stimulated pseudobulks vs 'copy the seen unstimulated profile' (RNA, Bolero gene head).

Units: Bolero's own stimulated pseudobulks of the five activity datasets (held out of the '<D>+Control'
records), restricted to a maximal set that shares no metacell (pseudobulks are overlapping neighbourhoods,
so the full 2,459 clean ones are not independent). Mixed pseudobulks (bench/<D>_mixed_pb.txt) are dropped.

Genes: per dataset, its top-15000 HVG (the gene head's training genes) inside Bolero's mm10 fold1 test
gene regions (BorzoiGeneRegions split 0, overlap-removed): DNA never seen by the gene head.

Truth: gene_data log1pCPM of the stimulated pseudobulk (Bolero's own gene target).
Baseline ('copy'): mean CPM over all clean control pseudobulks of the same dataset, same cell class and
matched control group (KA2h->PBS, EE*->Ctrl, X_Trap->X_Neg, Restraint+t->Handling+t, MS*->Ctrl), log1p.
Bolero: '<D>+Control' encoder; cell input = [p0 background (whitelist, tutorial 05), pseudobulk embedding];
no condition terms exist for these records. States: every independent stimulated pseudobulk + up to 4
clean control pseudobulks per (cell class, control group) for the predicted-LFC denominator.
"""
import os, sys, joblib, numpy as np, pandas as pd, pyranges as pr

R = "__BENCH_ROOT__"
SNAP = f"{R}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
PKG = f"{R}/venv/lib/python3.12/site-packages/bolero/pkg_data/borzoi"
OUT = f"{R}/stim_rna/sets"
DS = ["KA", "EE", "Fear", "Stress", "MultipleSclerosis"]
CTRL = {"KA": ["PBS"], "EE": ["Ctrl"], "Fear": ["10d_Neg", "24hr_Neg", "48hr_Neg"],
        "Stress": ["Handling+0", "Handling+15", "Handling+45", "Handling+180"], "MultipleSclerosis": ["Ctrl"]}
L, NCTRL_PRED = 524288, 4


def matched_control(d, g):
    if d == "Fear":
        return [g.replace("_Trap", "_Neg")]
    if d == "Stress":
        return [g.replace("Restraint", "Handling")]
    return CTRL[d]


def test_gene_regions():
    bed = pd.read_feather(f"{PKG}/gene_regions/mm10.GeneBorzoiRegion.feather")
    bed["Name"] = bed.Name.str.split(".").str[0]
    bed = bed.groupby("Chromosome", observed=True)[bed.columns].apply(lambda x: x.sort_values("Start").iloc[1:-1]).reset_index(drop=True)
    bed = bed.drop_duplicates("Name").reset_index(drop=True)
    plus = bed.Strand == "+"
    bed["MaskStart"] = np.where(plus, bed.GeneStart - bed.Start, bed.End - bed.GeneEnd) - 1
    bed["MaskEnd"] = np.where(plus, np.minimum(bed.GeneEnd - bed.Start, L), np.minimum(bed.End - bed.GeneStart, L))
    r = bed[bed.Fold != "."].copy(); r["Fold"] = r.Fold.astype(int); r["Original_Name"] = r.index
    P = {k: r[r.Fold.isin(v)] for k, v in {"train": [2, 3, 4, 5, 6, 7], "valid": [0], "test": [1]}.items()}
    pa = pr.PyRanges(P["test"]); bad = set()
    for o in ("train", "valid"):
        ov = pa.overlap(pr.PyRanges(P[o])).df
        if len(ov): bad |= set(ov.Original_Name)
    return P["test"][~P["test"].Original_Name.isin(bad)].set_index("Name")


def independent_set(sets, cands, seed_count=50):
    """largest metacell-disjoint subset over a min-degree greedy and random greedy orders"""
    def greedy(order):
        used, keep = set(), []
        for p in order:
            if not (sets[p] & used):
                keep.append(p); used |= sets[p]
        return keep
    deg = {p: sum(1 for q in cands if q != p and sets[p] & sets[q]) for p in cands}
    orders = [sorted(cands, key=lambda p: (deg[p], len(sets[p]), p))]
    orders += [list(np.random.default_rng(s).permutation(cands)) for s in range(seed_count)]
    return sorted(max((greedy(o) for o in orders), key=len))


def main():
    os.makedirs(OUT, exist_ok=True)
    regions = test_gene_regions()
    summary = []
    for d in DS:
        f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
        a = f["pseudobulk_annot"]; cc, gc = a.columns[0], a.columns[1]; pre = f"{d}.MetaCell"
        mixed = set(open(f"{R}/bench/{d}_mixed_pb.txt").read().split())
        a = a[~a.index.isin(mixed)]
        sets = {p: set(f["pseudobulk_records"][p]["cluster_ids"][pre]) for p in a.index}
        is_ctrl = a[gc].isin(CTRL[d])
        ctrl_keys = set(zip(a.loc[is_ctrl, cc], a.loc[is_ctrl, gc]))
        has_ctrl = [p for p in a.index[~is_ctrl]
                    if any((a.loc[p, cc], c) in ctrl_keys for c in matched_control(d, a.loc[p, gc]))]
        stim = independent_set(sets, has_ctrl)                    # only units that have a matched control class

        # genes: HVG inside clean fold1 test regions, present in gene_data
        gd = pd.read_feather(f"{SNAP}/gene_data/{d}+None.cond_pseudobulk.log1pCPM.feather")
        gd = gd.set_index(gd.columns[0]) if not np.issubdtype(gd.dtypes.iloc[0], np.number) else gd
        hvg = set(joblib.load(f"{SNAP}/gene_data/{d}+None.top15000_hvg.joblib"))
        genes = sorted(g for g in gd.columns if g in hvg and g in regions.index)

        # baseline and Bolero control states, per (class, control group)
        ctrl_sets = {}
        rng = np.random.default_rng(0)
        for (k, g), sub in a[is_ctrl].groupby([cc, gc]):
            ids = sorted(sub.index)
            ctrl_sets[(k, g)] = {"all": ids, "pred": sorted(rng.choice(ids, min(NCTRL_PRED, len(ids)), replace=False))}
        rows = []
        for p in stim:
            k, g = a.loc[p, cc], a.loc[p, gc]
            cg = matched_control(d, g)
            ctrl_all = sum((ctrl_sets.get((k, c), {}).get("all", []) for c in cg), [])
            ctrl_pred = sum((ctrl_sets.get((k, c), {}).get("pred", []) for c in cg), [])
            rows.append(dict(pseudobulk=p, cls=k, group=g, control_groups="|".join(cg), n_ctrl=len(ctrl_all),
                             ctrl_all="|".join(ctrl_all), ctrl_pred="|".join(ctrl_pred),
                             n_metacells=len(sets[p]), metacells="|".join(sorted(sets[p]))))
        U = pd.DataFrame(rows)
        U = U[U.n_ctrl > 0].reset_index(drop=True)                   # needs a matched control class
        ctrl_states = sorted({q for s in U.ctrl_pred for q in s.split("|") if q})

        # Bolero states: [p0 background from the control whitelist, pseudobulk embedding]
        fc = joblib.load(f"{SNAP}/pseudobulk/condition/control_only/{d}.pseudobulk_records_and_cond.cov5000000.joblib")
        wl = sorted(fc["ensemble_whitelist"])
        p0 = fc["meta_cell_emb"].loc[list(np.random.default_rng(42).choice(wl, min(1000, len(wl)), replace=False))].values.mean(0)
        names = list(U.pseudobulk) + ctrl_states
        cell = np.stack([np.concatenate([p0, f["pseudobulk_records"][p]["embedding"]]) for p in names]).astype(np.float32)
        joblib.dump({"names": names, "cell": cell, "cond": None,
                     "role": ["stim"] * len(U) + ["ctrl"] * len(ctrl_states)}, f"{OUT}/{d}_states.joblib")
        R_ = regions.loc[genes, ["Chromosome", "Start", "End", "Strand", "MaskStart", "MaskEnd", "Fold"]].reset_index()
        R_.to_csv(f"{OUT}/{d}_gene_regions.tsv", sep="\t", index=False)
        U.to_csv(f"{OUT}/{d}_units.tsv", sep="\t", index=False)
        # truth and copy baseline (log1p CPM)
        Y = gd.loc[U.pseudobulk, genes].values.astype(np.float32)
        cpm = lambda ids: np.expm1(gd.loc[ids, genes].values.astype(np.float64)).mean(0)
        Bc = np.stack([np.log1p(cpm(s.split("|"))) for s in U.ctrl_all]).astype(np.float32)
        np.savez_compressed(f"{OUT}/{d}_truth.npz", genes=np.array(genes), pseudobulk=U.pseudobulk.values, truth=Y, copy=Bc)
        summary.append(dict(dataset=d, stim_independent=len(U), units=U.groupby(["cls", "group"]).ngroups,
                            ctrl_states=len(ctrl_states), genes=len(genes)))
        print(summary[-1], flush=True)
    pd.DataFrame(summary).to_csv(f"{OUT}/summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
