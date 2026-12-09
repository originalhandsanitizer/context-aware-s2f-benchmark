"""Step 3: the fold-3 benchmark figures and tables with AlphaGenome 2 added. Same peaks, genes, truths, normalisation,
metrics and bootstrap as scooby_wholegene/compare_final.py (its functions are reused).

AG2 arms (each is included only if its predictions exist under preds/):
  ref-FOLD_1     fold-1 model (folds 3 and 4 held out), reference condition = the bone-marrow cell type
  cells-FOLD_1   fold-1 model, expression conditioning on cells of the cell type
  ref-ALL_FOLDS  default API model, trained on every fold (fold 3 SEEN), reference condition
Readout
  ATAC  predicted scATAC signal summed over the peak (run_ag2.py), from the selected track(s)
  RNA   the gene-level CPM that AG2's single-cell expression head reports for the gene (a whole-gene count, as in
        Bolero's truth), from the selected track(s) on the gene's strand; the cells arm uses the denoised head
Track selection (pick): tracks on the gene's strand or unstranded -> observed in training if any -> the protocol of
NeurIPS BMMC (10x, cellranger, nuclear) if any -> mean of what is left. For the reference arm this is the single
observed track of each condition; for the cells arm (no track is marked observed) it is the same protocol's track. The tracks used are written to results/ag2_tracks_used.tsv; check them.
Extra columns: the same scores on features outside every 1 Mb AG fold-1 training window ("strict").
usage: $SPY compare_ag2.py -> results/final_ag2_{atac,rna-bolero_truth}.tsv, figures/final_ag2_*_{a,b}.{png,pdf,jpg}
The scores and the scored values are kept in cache/scores_<tag>.pkl, so changing a title, colour or panel in models() / TITLES
and running again only redraws (seconds). RESCORE=1 $SPY compare_ag2.py reads the predictions and scores again.
"""
import os, io, glob, importlib.util, numpy as np, pandas as pd
B = "__BENCH_ROOT__"; A = os.environ.get("AG2_ROOT", f"{B}/ag2_bench")


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


cf = mod("cf", f"{B}/scooby_wholegene/compare_final.py"); s2 = mod("s2", f"{B}/scooby2/compare_scooby2.py")
ac = mod("ac", f"{B}/ag2_bench/ag2_common.py"); sc, sf, rc = cf.sc, cf.sf, cf.rc
ARMS = [("ref-FOLD_1", "AlphaGenome 2 (fold-1 model), cell-type lookup\n(a bone-marrow cell type seen in training, by name)", "#B23A48"),
        ("cells-FOLD_1", "AlphaGenome 2 (fold-1 model), cell expression\n(given scRNA-seq of 256 cells of the type)", "#D9668A"),
        ("ref-ALL_FOLDS", "AlphaGenome 2 (all-folds model), cell-type lookup\n(fold 3 SEEN in its training)", "#7A1F2B")]
PROTOCOL = ("scATAC-seq 10X-cellranger-nuclear", "scRNA-seq 10X 3-cellranger-nuclear")   # the protocol of NeurIPS BMMC in AG2's training
USED = []
HO = "\nAlphaGenome 2 fold-1 model: folds 3 and 4 held out from its training"
N_CELLS_ALT = "AlphaGenome 2 (fold-1 model), cell expression, protocol-specific expression head (10x 3' nuclear)"


def pick(meta, strand=None):
    m = meta.reset_index(drop=True); idx = np.arange(len(m))
    if strand is not None and "strand" in m:
        ok = m.strand.astype(str).isin([strand, "."]).values
        if ok.any(): idx = idx[ok]
    if "imputation_mode" in m:
        ob = m.imputation_mode.astype(str).values[idx] == "observed"
        if ob.any(): idx = idx[ob]
    nm = m.name.astype(str).values
    mu = np.array([any(p in nm[i] for p in PROTOCOL) for i in idx])       # expression conditioning marks no track as observed
    if mu.any(): idx = idx[mu]
    return idx


def load_ag2(arm, CT, PK, G, denoised=True):
    ga = pd.read_csv(f"{A}/gene_assign.tsv", sep="\t"); wid_of = ga.set_index("gene_id").wid.to_dict(); strand_of = ga.set_index("gene_id").Strand.to_dict()
    rows_of = {}
    for i, g in enumerate(G.gene_id.values): rows_of.setdefault(g, []).append(i)
    Pa = np.full((len(PK), len(CT)), np.nan); Pg = np.full((len(G), len(CT)), np.nan); cache = {}
    for j, ct in enumerate(CT):
        for f in glob.glob(f"{A}/preds/{arm}/{ac.slug(ct)}/w*.npz"):
            z = np.load(f); wid = int(os.path.basename(f)[1:-4])
            if "pid" in z.files and len(z["pid"]):
                k = ("a", str(z["atac_meta"]))
                if k not in cache:
                    meta = pd.read_json(io.StringIO(k[1])); cache[k] = pick(meta)
                    USED.append(dict(arm=arm, celltype=ct, output="SC_ATAC", strand=".", tracks=" | ".join(meta.name.astype(str).values[cache[k]]), n_returned=len(meta)))
                Pa[z["pid"], j] = z["atac_sum"][:, cache[k]].mean(1)
            den = denoised and "gexd" in z.files
            ids = np.array([x.split(".")[0] for x in (z["gened_id"] if den else z["gene_id"])]); val = z["gexd"] if den else z["gex"]; ms = str(z["gexd_meta"] if den else z["gex_meta"])
            for r in np.where([wid_of.get(x) == wid for x in ids])[0]:
                st = strand_of[ids[r]]; k = ("g", ms, st)
                if k not in cache:
                    meta = pd.read_json(io.StringIO(ms)); cache[k] = pick(meta, st)
                    USED.append(dict(arm=arm, celltype=ct, output="SC_GENE_EXPRESSION_DENOISED" if den else "SC_GENE_EXPRESSION", strand=st,
                                     tracks=" | ".join(meta.name.astype(str).values[cache[k]]), n_returned=len(meta)))
                Pg[rows_of.get(ids[r], []), j] = val[r, cache[k]].mean()
    return Pa, Pg


def models(kind):
    """key -> (panel title, colour, where it is drawn: True = panels a and b, "a" = panel a only, False = table only).
    Titles and colours are set here only and applied when drawing, so a redraw from the cached scores picks up any change."""
    atac = kind == "atac"
    d = {"scooby": ("Scooby (published)" if atac else "Scooby (published), whole-gene readout", "#D9822B", True), "ablation": (cf.N_DNA, cf.C_DNA, False),
         "dna_only": (cf.N_REF_OFF, cf.C_REF_OFF, True), "signal_aware": (cf.N_REF, cf.C_REF, True), "b10m": (cf.N_10M, cf.C_10M, False)}
    d.update({a: (nm, c, True) for a, nm, c in ARMS}); d["cells-FOLD_1/protocol_head"] = (N_CELLS_ALT, "#D9668A", False)
    d["average"] = (f"Dataset-average {'accessibility' if atac else 'expression'}\n(no model; same for every cell type)", cf.C_AVG, "a"); return d


TT = "; ground truth = whole-gene 10x counts (Bolero's definition)"
TITLES = {"ag2_atac": ("(a) Across-peak comparison, ATAC, NeurIPS BMMC, Scooby's held-out peaks (fold 3)" + HO,
                       "(b) Between-cell-type deviations (minus cell-type mean, minus peak mean), ATAC, same peaks" + HO),
          "ag2_rna-bolero_truth": ("(a) Across-gene comparison, RNA, NeurIPS BMMC, held-out fold-3 genes" + TT + HO,
                                   "(b) Between-cell-type deviations (minus cell-type mean, minus gene mean), RNA, same genes" + TT + HO)}


def score(M, T, mask, strict_out, unit, tag, kind):
    """M = [(key, predictions)]; the scores (with bootstrap) and the scored values go to cache/scores_<tag>.pkl"""
    n0 = int(mask.sum())
    for _, P in M: mask = mask & np.isfinite(P).all(1)
    idx = np.where(mask)[0]; print(f"\n{tag}: {len(idx)} {unit} scored ({n0 - len(idx)} dropped: no prediction from some model)", flush=True)
    t = cf.score_table([(k, None, P, None) for k, P in M], T, idx, M[0][0]).rename(columns={"model": "key"}); st = idx[~strict_out[idx]]
    for k, (_, P) in enumerate(M):
        r = sc.metrics(P[st], T[st]); t.loc[k, "across_r_strict"] = r["across_mean"]; t.loc[k, "deviation_r_strict"] = r["dev_r"]
    t["n_strict"] = len(st)
    pd.to_pickle(dict(keys=[k for k, _ in M], P=[P[idx] for _, P in M], T=T[idx], table=t, unit=unit, kind=kind), f"{A}/cache/scores_{tag}.pkl")


def render(tag):
    """table and figures from the cached scores; no scoring is repeated"""
    z = pd.read_pickle(f"{A}/cache/scores_{tag}.pkl"); S = models(z["kind"]); t = z["table"].copy(); T = z["T"]
    t.insert(0, "model", [S[k][0].replace("\n", " ") for k in t.key]); t.to_csv(f"{A}/results/final_{tag}.tsv", sep="\t", index=False)
    print(f"\n{tag}: {len(T)} {z['unit']}"); print(t.drop(columns="key").round(4).to_string(index=False), flush=True)
    cf.draw([(S[k][0], S[k][1], P, S[k][2]) for k, P in zip(z["keys"], z["P"])], T, np.arange(len(T)), z["unit"], tag, *TITLES[tag])


def score_all():
    CT, rna, atac = sc.load(); assert list(CT) == ac.CT, "cell-type order differs from ag2_common.CT"
    PK, G = atac["feat"], rna["feat"]; n, R, GD, W0 = len(PK), cf.R, cf.GD, f"{B}/scooby_wholegene"
    want = os.environ.get("AG2_ARMS")                    # e.g. AG2_ARMS=ref-FOLD_1 scores one arm while another is still running
    arms = [(a, *load_ag2(a, CT, PK, G)) for a, _, _ in ARMS if glob.glob(f"{A}/preds/{a}/*/w*.npz") and (not want or a in want.split(","))]
    # table only: the cells arm read from the protocol-specific expression head instead of the denoised head
    alt = [("cells-FOLD_1/protocol_head", load_ag2("cells-FOLD_1", CT, PK, G, denoised=False)[1])] if "cells-FOLD_1" in [x[0] for x in arms] else []
    if not arms: raise SystemExit("no AG2 predictions under preds/ yet")
    for a, Pa, Pg in arms:
        print(f"{a}: peaks with a prediction {int(np.isfinite(Pa).all(1).sum())}, genes {int(np.isfinite(Pg).all(1).sum())}; cell types complete "
              f"ATAC {int(np.isfinite(Pa[PK.set.values == 'S']).all(0).sum())}/21", flush=True)
    pd.DataFrame(USED).drop_duplicates(["arm", "output", "strand", "tracks"]).to_csv(f"{A}/results/ag2_tracks_used.tsv", sep="\t", index=False)
    M = [("scooby", atac["scooby"]), ("ablation", sf.load_retrained(f"{R}/preds/nosignal-clean-rep0-e20-none_*.npz", CT, n)),
         ("dna_only", sf.load_retrained(f"{R}/preds/signal-clean-rep0-e20-none_*.npz", CT, n)), ("signal_aware", sf.load_retrained(f"{R}/preds/signal-clean-rep0-e20-ref_*.npz", CT, n)),
         ("b10m", sf.load_retrained(f"{R}/preds/b10m_bin_*.npz", CT, n))] + [(a, Pa) for a, Pa, _ in arms] + [("average", atac["reference"])]
    T = atac["T"]; out = s2.ag_train_window(PK.Chromosome.values, PK.Start.values, PK.End.values)
    score(M, T, (PK.set == "S").values & np.isfinite(T).all(1), out, "peaks", "ag2_atac", "atac")
    n = len(G); T = rc.bolero_truth(CT, G)
    M = [("scooby", rc.load_scooby_genes(f"{W0}/preds/genes_*.npz", CT, n)), ("ablation", rc.load_gene(f"{GD}/preds/nosignal-e20-none_*.npz", CT, n)),
         ("dna_only", rc.load_gene(f"{GD}/preds/signal-e20-none_*.npz", CT, n)), ("signal_aware", rc.load_gene(f"{GD}/preds/signal-e20-ref_*.npz", CT, n)),
         ("b10m", rna["Bolero"])] + [(a, Pg) for a, _, Pg in arms] + alt + [("average", rna["reference"])]
    ga = pd.read_csv(f"{A}/gene_assign.tsv", sep="\t").set_index("gene_id").reindex(G.gene_id.values)
    gout = np.zeros(n, bool); ok = ga.gStart.notna().values
    gout[ok] = s2.ag_train_window(ga.Chromosome.values[ok].astype(str), ga.gStart.values[ok].astype(int), ga.gEnd.values[ok].astype(int))
    score(M, T, (G.set == "S").values & (G.bolero_fold.astype(str) == "3").values & np.isfinite(T).all(1), gout, "genes", "ag2_rna-bolero_truth", "rna")
    print("scored; tracks used: results/ag2_tracks_used.tsv")


def main():
    cf.W = A; [os.makedirs(f"{A}/{d}", exist_ok=True) for d in ("results", "figures", "cache")]
    if os.environ.get("RESCORE") or not all(os.path.exists(f"{A}/cache/scores_{t}.pkl") for t in TITLES): score_all()
    for t in TITLES: render(t)
    print("saved")


if __name__ == "__main__":
    main()
