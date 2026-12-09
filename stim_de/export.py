"""Metacell labels (bench/prep_hard.units_for: one side, unique class and group) and raw metacell counts on the
training-fold features of the stimulation benchmark: 1,000 genes (RNA) and the train-window peaks (ATAC)."""
import os, sys, collections, numpy as np, pandas as pd, anndata as ad
sys.path.insert(0, "__BENCH_ROOT__/bench"); sys.path.insert(0, "__BENCH_ROOT__/stim_ceiling")
from prep_hard import units_for
from ceilings import read_rows, SNAP
B = "__BENCH_ROOT__"
TEST = os.environ.get("STIM_FOLD") == "test"     # held-out (test-fold) features instead of training-fold
SUF = "_test" if TEST else ""
for d in ["KA", "EE", "Fear", "Stress", "MultipleSclerosis"]:
    f, units, _, _ = units_for(d)
    lab = {m: (u["cls"], u["grp"], u["is_ctrl"]) for u in units for m in u["metacells"]}
    mcs = sorted(lab)
    genes = np.load(f"{B}/stim_rna/sets/{d}_truth{'' if TEST else '_train'}.npz", allow_pickle=True)["genes"]
    path = f"{SNAP}/metacell/adata/gene/{d}.meta_cell.gene_count.h5ad"
    var = ad.read_h5ad(path, backed="r").var_names.str.split(".").str[0]
    G, _ = read_rows(path, mcs, pd.Series(np.arange(len(var)), index=var).loc[genes].values)
    peaks = np.load(f"{B}/stim_atac/sets/{d}_truth_{'test' if TEST else 'train'}.npz", allow_pickle=True)["genes"]
    A, _ = read_rows(f"{SNAP}/metacell/adata/peak/{d}.meta_cell.peak_count.h5ad", mcs, peaks.astype(int))
    np.savez_compressed(f"{B}/stim_de/{d}_counts{SUF}.npz", metacells=np.array(mcs), cls=np.array([lab[m][0] for m in mcs]),
                        grp=np.array([lab[m][1] for m in mcs]), is_ctrl=np.array([lab[m][2] for m in mcs]),
                        genes=genes, rna=G.astype(np.int32), peaks=peaks, atac=A.astype(np.int32))
    print(d, len(mcs), "metacells", G.shape, A.shape, flush=True)
