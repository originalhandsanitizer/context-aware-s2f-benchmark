"""Fold-4 copy of the benchmark sets (scooby_bench/prep.py made the fold-3 ones), so every model can be scored on both
held-out folds and the two scores averaged. Fold 4 is the validation fold of Scooby and of the retrained Bolero and the
test fold of the AlphaGenome 2 fold-1 model; fold 3 is the other way round.
  peaks  Scooby's validation peaks (val_peaks.csv; all inside Borzoi fold-4 sequences), set = "S"
  genes  Scooby's validation genes (val_gene_sequences.csv); scored where Bolero's gene window is also fold 4
Same file layout as scooby_bench/sets, written to fold4/sets (pid and gene rows are numbered within this directory):
  peaks.tsv, atac_truth.npy, atac_reference.npy, scooby_tiles.tsv, bolero_tiles.tsv, bolero_peaks_infer.tsv,
  genes.pkl, bolero_gene_regions.tsv, rna_reference.npy, b10m_states_pure.joblib
usage: $SPY fold4/prep_fold4.py
"""
import os, importlib.util, joblib, numpy as np, pandas as pd, pyBigWig

B = "__BENCH_ROOT__"; OUT = f"{B}/fold4/sets"; FOLD = "4"
s = importlib.util.spec_from_file_location("prep", f"{B}/scooby_bench/prep.py"); prep = importlib.util.module_from_spec(s); s.loader.exec_module(prep)
D, L, SW, NBIN, CROP, BOUT, CT, SNAP = prep.D, prep.L, prep.SW, prep.NBIN, prep.CROP, prep.BOUT, prep.CT, prep.SNAP


def main():
    os.makedirs(OUT, exist_ok=True)
    cs = pd.read_csv(prep.FAI, sep="\t", header=None, index_col=0)[1]
    exons, first, gfeat = prep.read_gtf(); bed, _ = prep.bolero_gene_regions(); id2region = bed.set_index("Name")

    # ---- genes (as prep.py does for set S)
    G = pd.read_csv(f"{D}/val_gene_sequences.csv", sep="\t", header=None, names=["Chromosome", "Start", "End", "gene_name", "Strand"]); G["set"] = "S"
    G = G[(G.Start - (L - SW) // 2 >= 0) & (G.End + (L - SW) // 2 <= G.Chromosome.map(cs))]
    G = G[G.gene_name.isin(exons)].reset_index(drop=True)
    G["bins"] = [prep.output_slice(exons[n], s) for n, s in zip(G.gene_name, G.Start)]
    G = G[G.bins.map(len) > 0].reset_index(drop=True)
    name2id = gfeat.groupby(["gene_name", "Chromosome"]).gene_id.apply(list).to_dict()

    def bid(r):
        ids = [i for i in name2id.get((r.gene_name, r.Chromosome), []) if i in id2region.index]
        return ids[0] if len(ids) == 1 else None
    ids = [bid(r) for r in G.itertuples()]; G["gene_id"] = pd.Series(ids, index=G.index, dtype=object)
    G["bolero_fold"] = [str(id2region.loc[i, "Fold"]) if isinstance(i, str) else "" for i in ids]
    G["bins"] = G.bins.map(lambda b: b.tolist()); G["use"] = True
    print("genes", len(G), "| Bolero fold of Scooby's validation genes:", G.bolero_fold.value_counts().to_dict())
    G.to_pickle(f"{OUT}/genes.pkl")
    BG = id2region.loc[G.gene_id.dropna().unique(), ["Chromosome", "Start", "End", "Strand", "MaskStart", "MaskEnd", "Fold"]].reset_index()
    BG.to_csv(f"{OUT}/bolero_gene_regions.tsv", sep="\t", index=False)
    ref = pd.Series(joblib.load(f"{SNAP}/gene_data/NeurIPSBMMC+None.cond_pseudobulk.log1pCPM.reference.joblib.gz"))
    np.save(f"{OUT}/rna_reference.npy", np.expm1(ref.reindex(G.gene_id).values.astype(float)))

    # ---- peaks
    P = pd.read_csv(f"{D}/val_peaks.csv")[["Chromosome", "Start", "End"]]; P["set"] = "S"
    P = P.drop_duplicates(["Chromosome", "Start", "End"]).sort_values(["Chromosome", "Start"]).reset_index(drop=True); P["pid"] = np.arange(len(P))
    A = np.zeros((len(P), len(CT)))
    for j, ct in enumerate(CT):
        bw = pyBigWig.open(f"{D}/pseudobulks/atac.{prep.fname(ct)}.bw")
        A[:, j] = [bw.stats(r.Chromosome, int(r.Start), int(r.End), type="sum", exact=True)[0] or 0.0 for r in P.itertuples()]
        print("atac truth", ct, flush=True)
    np.save(f"{OUT}/atac_truth.npy", A)
    bw = pyBigWig.open(f"{SNAP}/reference_bigwig/NeurIPSBMMC/reference.bw")
    np.save(f"{OUT}/atac_reference.npy", np.array([bw.stats(r.Chromosome, int(r.Start), int(r.End), type="sum", exact=True)[0] or 0.0 for r in P.itertuples()]))
    st, sa = prep.greedy_tiles(P, NBIN * 32, (L - SW) // 2, cs); bt, ba = prep.greedy_tiles(P, BOUT, CROP, cs)
    P["scooby_tile"], P["bolero_tile"] = sa, ba
    P.to_csv(f"{OUT}/peaks.tsv", sep="\t", index=False)
    st.to_csv(f"{OUT}/scooby_tiles.tsv", sep="\t", index=False); bt.to_csv(f"{OUT}/bolero_tiles.tsv", sep="\t", index=False)
    P.rename(columns={"bolero_tile": "tile"})[["tile", "pid", "Chromosome", "Start", "End"]].to_csv(f"{OUT}/bolero_peaks_infer.tsv", sep="\t", index=False)
    print("peaks", len(P), "| tiles: scooby", len(st), "bolero", len(bt), "| unassigned", int((sa < 0).sum()), int((ba < 0).sum()))

    # ---- Bolero-10M gene states: the label-pure pseudobulks (the ones score.py keeps), in one file
    pur = pd.read_csv(f"{B}/scooby_bench/sets/bolero_pseudobulk_purity.tsv", sep="\t"); pure = set(pur.pseudobulk[pur.purity >= 0.9999])
    parts = [joblib.load(f"{B}/scooby_bench/sets/{f}.joblib") for f in ("bolero_states6", "bolero_states_rest")]
    names = np.concatenate([np.asarray(p["names"]) for p in parts]); cell = np.concatenate([p["cell"] for p in parts]); ctp = np.concatenate([np.asarray(p["celltype"]) for p in parts])
    k = np.isin(names, list(pure)); assert len(set(names[k])) == k.sum()
    joblib.dump({"names": list(names[k]), "cell": cell[k], "cond": None, "celltype": list(ctp[k])}, f"{OUT}/b10m_states_pure.joblib")
    print("Bolero-10M pure states", int(k.sum()), "of", len(names), "| cell types", len(set(ctp[k])))


if __name__ == "__main__":
    main()
