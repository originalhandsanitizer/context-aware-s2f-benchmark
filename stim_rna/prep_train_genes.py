"""Training-fold genes for the same units/states as prep.py (left column of the 2x2: DNA and control
expression seen in training, only the stimulated state is new).

Genes: per dataset, 1,000 random HVG (seed 0) inside Bolero's mm10 TRAIN gene regions (folds 2-7, after
Bolero's overlap removal against valid/test), present in gene_data. Truth and the copy baseline as in prep.py.
"""
import joblib, numpy as np, pandas as pd, pyranges as pr
from prep import R, SNAP, PKG, OUT, DS, L

NGENE = 1000


def train_gene_regions():
    bed = pd.read_feather(f"{PKG}/gene_regions/mm10.GeneBorzoiRegion.feather")
    bed["Name"] = bed.Name.str.split(".").str[0]
    bed = bed.groupby("Chromosome", observed=True)[bed.columns].apply(lambda x: x.sort_values("Start").iloc[1:-1]).reset_index(drop=True)
    bed = bed.drop_duplicates("Name").reset_index(drop=True)
    plus = bed.Strand == "+"
    bed["MaskStart"] = np.where(plus, bed.GeneStart - bed.Start, bed.End - bed.GeneEnd) - 1
    bed["MaskEnd"] = np.where(plus, np.minimum(bed.GeneEnd - bed.Start, L), np.minimum(bed.End - bed.GeneStart, L))
    r = bed[bed.Fold != "."].copy(); r["Fold"] = r.Fold.astype(int); r["Original_Name"] = r.index
    P = {k: r[r.Fold.isin(v)] for k, v in {"train": [2, 3, 4, 5, 6, 7], "valid": [0], "test": [1]}.items()}
    pa = pr.PyRanges(P["train"]); bad = set()
    for o in ("valid", "test"):
        ov = pa.overlap(pr.PyRanges(P[o])).df
        if len(ov): bad |= set(ov.Original_Name)
    return P["train"][~P["train"].Original_Name.isin(bad)].set_index("Name")


def main():
    regions = train_gene_regions()
    for d in DS:
        U = pd.read_csv(f"{OUT}/{d}_units.tsv", sep="\t", keep_default_na=False)
        gd = pd.read_feather(f"{SNAP}/gene_data/{d}+None.cond_pseudobulk.log1pCPM.feather")
        hvg = set(joblib.load(f"{SNAP}/gene_data/{d}+None.top15000_hvg.joblib"))
        pool = sorted(g for g in gd.columns if g in hvg and g in regions.index)
        genes = sorted(np.random.default_rng(0).choice(pool, min(NGENE, len(pool)), replace=False))
        regions.loc[genes, ["Chromosome", "Start", "End", "Strand", "MaskStart", "MaskEnd", "Fold"]].reset_index() \
            .to_csv(f"{OUT}/{d}_gene_regions_train.tsv", sep="\t", index=False)
        Y = gd.loc[U.pseudobulk, genes].values.astype(np.float32)
        cpm = lambda ids: np.expm1(gd.loc[ids, genes].values.astype(np.float64)).mean(0)
        Bc = np.stack([np.log1p(cpm(s.split("|"))) for s in U.ctrl_all]).astype(np.float32)
        np.savez_compressed(f"{OUT}/{d}_truth_train.npz", genes=np.array(genes), pseudobulk=U.pseudobulk.values, truth=Y, copy=Bc)
        print(d, "train-fold HVG pool", len(pool), "-> used", len(genes), flush=True)


if __name__ == "__main__":
    main()
