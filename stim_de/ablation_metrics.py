"""Step-by-step ablation of Bolero's stimulation prediction (seen DNA = training-fold peaks; unseen cell state = the 742
canonical held-out stimulated pseudobulks, UNITS=_canon), one component changed at a time:
  model        Bolero-10M (Borzoi10M; no AP-1 input) or Bolero-AP1 (Bolero10M+AP1)
  cell state   embedding of the matched control pseudobulks or of the stimulated pseudobulk itself
  AP-1 input   none / the controls' own score / the stimulated group's measured score / the paper's dial (high value)
  reference    reference track off (DNA-only) or on
Variants are read from the existing runs (stim_atac/score.py through PRED_DIR): the prediction for the stimulated
pseudobulk (a1) of each arm, and, for the control-state variants, the arm's prediction for the matched controls (a2).
Baseline: copy the observed matched control (a3).

Metrics (Scooby ED Fig. 5 style, several views of the same predictions):
  profile_all   per pseudobulk, Pearson r(predicted, observed stimulated log1p CPM) on the unit's high-coverage peaks
  profile_de    the same on the unit's DA peaks (metacell DESeq2 padj < 0.05, |log2FC| > 1; >= 5 peaks)
  change        per unit, r(predicted LFC, observed full-depth LFC) on high-coverage peaks (hicov.py, model_r);
                undefined for the copy and the control-state variants (no predicted change)
  across        per dataset and peak, r across the dataset's stimulated pseudobulks (Scooby's 'across cell types');
                peaks = high coverage in >= half of the dataset's units; median over peaks
Ceilings: profile_all / profile_de from obs_ceiling (per pseudobulk, sqrt split-half reliability); change from hicov.py
(per unit); across: K = 20 metacell split-halves of every stimulated pseudobulk, per-peak across-pseudobulk r between
halves, Spearman-Brown, sqrt, median over peaks.
Writes stim_de/ablation/{per_pb.tsv, change.tsv, across.tsv}.
"""
import os, sys, joblib, numpy as np, pandas as pd
os.environ.setdefault("UNITS", "_canon"); os.environ.setdefault("MINC", "10"); os.environ.setdefault("MOD", "ATAC")
B = "__BENCH_ROOT__"; MOD = os.environ.get("MOD", "ATAC"); OUTD = f"{B}/stim_de/ablation" + ("_RNA" if MOD == "RNA" else "")
sys.path.insert(0, f"{B}/stim_de"); sys.path.insert(0, f"{B}/stim_atac")
from de_figs import DS, corr, load_module, de_sets
from fig_a_merged import hicov_masks
from prep import metacell_rows, SNAP

# arm -> (PRED_DIR or None = default Borzoi10M run, hicov.py MTAG of its LFC table)
ARMS = {"bz": (None, ""), "bzdna": (f"{B}/stim_ap1/out/borzoi_dna", "_bzdna"),
        "ours": (f"{B}/stim_ap1/out/ours_pooled", "_ap1ours"), "oursdna": (f"{B}/stim_ap1/out/ours_pooled_dna", "_ap1oursdna"),
        "meas": (f"{B}/stim_ap1/pred/measured_pooled", "_ap1meas"), "measdna": (f"{B}/stim_ap1/pred/measured_pooled_dna", "_ap1measdna"),
        "emb": (f"{B}/stim_ap1/pred/embonly_pooled", "_ap1emb"), "embdna": (f"{B}/stim_ap1/pred/embonly_pooled_dna", "_ap1embdna"),
        "paperref": (f"{B}/stim_ap1/pred/paperref", "_ap1paperref"), "paper": (f"{B}/stim_ap1/pred/paper", "_ap1paper"),
        "stimpaper": (f"{B}/stim_ap1/pred/stimpaper_pooled", "_ap1stimpaper"), "stimpaperdna": (f"{B}/stim_ap1/pred/stimpaper_pooled_dna", "_ap1stimpaperdna"),
        "randctrl": (f"{B}/stim_ap1/pred/randctrl_pooled", "_ap1randctrl"), "randctrldna": (f"{B}/stim_ap1/pred/randctrl_pooled_dna", "_ap1randctrldna"),
        "randstim": (f"{B}/stim_ap1/pred/randstim_pooled", "_ap1randstim"), "randstimdna": (f"{B}/stim_ap1/pred/randstim_pooled_dna", "_ap1randstimdna"),
        "shufctrl": (f"{B}/stim_ap1/pred/shufctrl_pooled", "_ap1shufctrl"), "shufctrldna": (f"{B}/stim_ap1/pred/shufctrl_pooled_dna", "_ap1shufctrldna"),
        "shufstim": (f"{B}/stim_ap1/pred/shufstim_pooled", "_ap1shufstim"), "shufstimdna": (f"{B}/stim_ap1/pred/shufstim_pooled_dna", "_ap1shufstimdna")}
# variant -> {ref: (arm, prediction key)}; a1 = prediction for the stimulated pseudobulk, a2 = for its matched controls
VARIANTS = {"B10_ctrl": {False: ("bzdna", "a2"), True: ("bz", "a2")},
            "B10_stim": {False: ("bzdna", "a1"), True: ("bz", "a1")},
            "AP1_ctrl_ctrl": {False: ("oursdna", "a2"), True: ("ours", "a2")},
            "AP1_ctrl_meas": {False: ("measdna", "a1"), True: ("meas", "a1")},
            "AP1_ctrl_paper": {False: ("paper", "a1"), True: ("paperref", "a1")},
            "AP1_stim_ctrl": {False: ("embdna", "a1"), True: ("emb", "a1")},
            "AP1_stim_stim": {False: ("oursdna", "a1"), True: ("ours", "a1")},
            "AP1_stim_paper": {False: ("stimpaperdna", "a1"), True: ("stimpaper", "a1")},
            "AP1_ctrl_rand": {False: ("randctrldna", "a1"), True: ("randctrl", "a1")},
            "AP1_stim_rand": {False: ("randstimdna", "a1"), True: ("randstim", "a1")},
            "AP1_ctrl_shuf": {False: ("shufctrldna", "a1"), True: ("shufctrl", "a1")},
            "AP1_stim_shuf": {False: ("shufstimdna", "a1"), True: ("shufstim", "a1")}}
if MOD == "RNA":                                       # gene-head models (Borzoi10M-Gene, Bolero10M+AP1-Gene)
    R_ = f"{B}/stim_ap1/rna"
    ARMS = {"bz": (None, "_light_bz"), "bzdna": (f"{R_}/out/borzoi_dna", "_light_bzdna"),
            "ours": (f"{R_}/out/ours_pooled", "_ap1ours"), "oursdna": (f"{R_}/out/ours_pooled_dna", "_ap1oursdna"),
            "meas": (f"{R_}/pred/measured_pooled", "_light_ap1meas"), "measdna": (f"{R_}/pred/measured_pooled_dna", "_light_ap1measdna"),
            "shufctrl": (f"{R_}/pred/shufctrl_pooled", "_ap1shufctrl"), "shufctrldna": (f"{R_}/pred/shufctrl_pooled_dna", "_ap1shufctrldna"),
            "randctrl": (f"{R_}/pred/randctrl_pooled", "_ap1randctrl"), "randctrldna": (f"{R_}/pred/randctrl_pooled_dna", "_ap1randctrldna"),
            "shufstim": (f"{R_}/pred/shufstim_pooled", "_ap1shufstim"), "shufstimdna": (f"{R_}/pred/shufstim_pooled_dna", "_ap1shufstimdna"),
            "randstim": (f"{R_}/pred/randstim_pooled", "_ap1randstim"), "randstimdna": (f"{R_}/pred/randstim_pooled_dna", "_ap1randstimdna")}
    ARMS = {a: v for a, v in ARMS.items() if v[0] is None or os.path.isdir(v[0]) and os.listdir(v[0])}
    VARIANTS = {v: {r: ak for r, ak in refs.items() if ak[0] in ARMS} for v, refs in VARIANTS.items()}   # keep the reference settings that were run
    VARIANTS = {v: refs for v, refs in VARIANTS.items() if refs}
K_ACROSS = 20


def stores():
    S = {}
    for arm, (pdir, _) in ARMS.items():
        if pdir: os.environ["PRED_DIR"] = pdir
        else: os.environ.pop("PRED_DIR", None)
        sc = load_module(f"{B}/{'stim_rna' if MOD == 'RNA' else 'stim_atac'}/score.py"); t, st = sc.score_set("train")
        S[arm] = (t, st); print("loaded", arm, len(t), flush=True)
    return S


def across_ceiling(d, pbs, keep, feats):
    """median over peaks of sqrt(SB(r across pseudobulks between metacell halves))"""
    f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
    mem = {p: list(f["pseudobulk_records"][p]["cluster_ids"][f"{d}.MetaCell"]) for p in pbs}
    mcs = sorted({m for v in mem.values() for m in v})
    if MOD == "RNA":                                     # gene counts, each half normalised by its full UMI library
        sys.path.insert(0, f"{B}/stim_ceiling"); import anndata as ad
        from ceilings import read_rows
        path = f"{SNAP}/metacell/adata/gene/{d}.meta_cell.gene_count.h5ad"
        var = ad.read_h5ad(path, backed="r").var_names.str.split(".").str[0]
        Cm, lib = read_rows(path, mcs, pd.Series(np.arange(len(var)), index=var).loc[np.asarray(feats).astype(str)].values)
        Mc = pd.DataFrame(Cm, index=mcs); LIB = pd.Series(lib, index=mcs)
    else:
        Mc = pd.DataFrame(metacell_rows(d, mcs, feats.astype(int) if feats.dtype.kind in "iu" else feats), index=mcs); LIB = None
    rng = np.random.default_rng(0); R = []
    for _ in range(K_ACROSS):
        A, Bh = [], []
        for p in pbs:
            ms = rng.permutation(mem[p]); h = max(1, len(ms) // 2)
            a, b = Mc.loc[ms[:h]].values.sum(0), Mc.loc[ms[h:]].values.sum(0)
            na, nb = (a.sum(), b.sum()) if LIB is None else (LIB.loc[ms[:h]].sum(), LIB.loc[ms[h:]].sum())
            A.append(np.log1p(a / na * 1e6)[keep]); Bh.append(np.log1p(b / nb * 1e6)[keep])
        R.append(rowcorr(np.stack(A), np.stack(Bh)))
    r = np.nanmean(np.stack(R), 0); rel = 2 * r / (1 + r)
    return float(np.nanmedian(np.sqrt(np.clip(rel, 0, None)))), float(np.nanmedian(rel))


def rowcorr(A, Bm):
    A = A - A.mean(0); Bm = Bm - Bm.mean(0); den = np.sqrt((A * A).sum(0) * (Bm * Bm).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (A * Bm).sum(0) / den, np.nan)


def main():
    os.makedirs(OUTD, exist_ok=True)
    S = stores(); HC = hicov_masks(MOD, 10); DE = de_sets(MOD)
    t0 = S["bz"][0]
    for a_ in [a_ for a_, (_, st) in S.items() if len(st) < len(S["bz"][1])]:     # arm not (yet) run for the stimulated pseudobulks
        print("dropping arm", a_, flush=True); S.pop(a_)
    for v in list(VARIANTS):                                  # keep a variant if at least one reference setting was run
        VARIANTS[v] = {r: ak for r, ak in VARIANTS[v].items() if ak[0] in S}
        if not VARIANTS[v]: VARIANTS.pop(v)
    common = set.intersection(*[set(st) for _, st in S.values()])           # pseudobulks predicted by every arm
    for a_, (_, st) in S.items():
        miss = set(S["bz"][1]) - set(st)
        if miss: print("arm", a_, "lacks", len(miss), "pseudobulks, e.g.", sorted(miss)[:3], flush=True)
    t0 = t0[[(d_, p_) in common for d_, p_ in zip(t0.dataset, t0.pseudobulk)]].reset_index(drop=True)
    print("pseudobulks scored:", len(t0), flush=True)
    # consistency: the control predictions of the Bolero-AP1 arms that reuse the own-AP-1 control runs must agree
    for a in [a for a in ("meas", "emb") if a in S and MOD == "ATAC"]:
        k = next(iter(S[a][1])); assert np.allclose(S[a][1][k]["pc"], S["ours"][1][k]["pc"], rtol=1e-4, atol=1e-6), a
    rows = []
    for _, r in t0.iterrows():
        key = (r.dataset, r.pseudobulk); base = S["bz"][1][key]; feats = np.asarray(base["genes"]).astype(str)
        m_all = HC[(r.dataset, r.cls, r.group)].reindex(feats).fillna(False).values.astype(bool)
        m_de = m_all & np.isin(feats, list(DE.get((r.dataset, r.cls, r.group), set())))
        y = base["y"]; row = dict(dataset=r.dataset, unit=r.unit, pseudobulk=r.pseudobulk, n_all=int(m_all.sum()), n_de=int(m_de.sum()))
        row["copy_all"] = corr(base["a3"][m_all], y[m_all]); row["copy_de"] = corr(base["a3"][m_de], y[m_de]) if m_de.sum() >= 5 else np.nan
        for v, refs in VARIANTS.items():
            for ref, (arm, k) in refs.items():
                s = S[arm][1][key]; assert np.allclose(s["y"], y)
                tag = f"{v}|{'ref' if ref else 'noref'}"
                row[f"{tag}|all"] = corr(s[k][m_all], y[m_all])
                row[f"{tag}|de"] = corr(s[k][m_de], y[m_de]) if m_de.sum() >= 5 else np.nan
        rows.append(row)
    P = pd.DataFrame(rows); P.to_csv(f"{OUTD}/per_pb.tsv", sep="\t", index=False, float_format="%.5f")
    print("per pseudobulk", P.shape, flush=True)
    # change: unit-level LFC r from hicov.py tables
    ch = []
    for v, refs in VARIANTS.items():
        for ref, (arm, k) in refs.items():
            if k == "a2": continue
            f_ = f"{B}/stim_de/{MOD.lower()}_hicov10_canon{ARMS[arm][1]}_ceilings_units.tsv"
            if not os.path.exists(f_): print("no change table", f_); continue
            u = pd.read_csv(f_, sep="\t")
            u = u[u.peak_set.isin(["hicov", "hicov_DE"])].assign(variant=v, ref=ref)
            ch.append(u)
    pd.concat(ch).to_csv(f"{OUTD}/change.tsv", sep="\t", index=False, float_format="%.5f")
    # across pseudobulks, per dataset
    ac = []
    for d in DS:
        td = t0[t0.dataset == d]; pbs = list(td.pseudobulk)
        feats = np.asarray(S["bz"][1][(d, pbs[0])]["genes"]).astype(str)
        hc = np.stack([HC[(d, k, g)].reindex(feats).fillna(False).values for (k, g) in td[["cls", "group"]].drop_duplicates().itertuples(index=False)])
        keep = hc.mean(0) >= 0.5
        Y = np.stack([S["bz"][1][(d, p)]["y"][keep] for p in pbs])
        rec = dict(dataset=d, n_pb=len(pbs), n_peaks=int(keep.sum()))
        rec["copy"] = float(np.nanmedian(rowcorr(np.stack([S["bz"][1][(d, p)]["a3"][keep] for p in pbs]), Y)))
        for v, refs in VARIANTS.items():
            for ref, (arm, k) in refs.items():
                X = np.stack([S[arm][1][(d, p)][k][keep] for p in pbs])
                rec[f"{v}|{'ref' if ref else 'noref'}"] = float(np.nanmedian(rowcorr(X, Y)))
        cols = feats if MOD == "RNA" else np.sort(pd.read_csv(f"{B}/bench/{d}_train_peaks.tsv", sep="\t").pid.unique())
        assert np.array_equal(np.asarray(cols).astype(str), feats), d
        rec["ceiling_sqrt"], rec["ceiling_rel"] = across_ceiling(d, pbs, keep, cols)
        ac.append(rec); print("across", d, {k: round(v, 3) for k, v in rec.items() if isinstance(v, float)}, flush=True)
    pd.DataFrame(ac).to_csv(f"{OUTD}/across.tsv", sep="\t", index=False, float_format="%.5f")
    print("ABLATION DONE")


if __name__ == "__main__":
    main()
