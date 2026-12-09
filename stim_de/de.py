"""Per unit (dataset x cell class x stimulated group): DESeq2 (PyDESeq2, Wald test, design ~ condition) on metacell
counts, stimulated metacells vs metacells of the matched control group(s) of the same cell class.
Metacells (~70 cells) are the samples: no cell-level counts are released, and metacells mix animals, so this is
cell-level (pseudo-replicated) evidence, not an animal-level test. Size factors: poscounts. Features with < 10
counts in the unit are dropped. Significant: BH padj < 0.05 and |log2FC| > 1."""
import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from pydeseq2.default_inference import DefaultInference
mod, d = sys.argv[1], sys.argv[2]
B = "__BENCH_ROOT__"
CTRL = {"KA": ["PBS"], "EE": ["Ctrl"], "MultipleSclerosis": ["Ctrl"]}
mc = lambda g: [g.replace("_Trap", "_Neg")] if d == "Fear" else [g.replace("Restraint", "Handling")] if d == "Stress" else CTRL[d]
SUF = "_test" if os.environ.get("STIM_FOLD") == "test" else ""      # test-fold features
z = np.load(f"{B}/stim_de/{d}_counts{SUF}.npz", allow_pickle=True)
X = z["rna"] if mod == "RNA" else z["atac"]; feats = z["genes"] if mod == "RNA" else z["peaks"]
U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units.tsv", sep="\t", keep_default_na=False)[["cls", "group"]].drop_duplicates()
out = []
for k, g in U.itertuples(index=False):
    s = (z["cls"] == k) & (z["grp"] == g) & ~z["is_ctrl"]
    c = (z["cls"] == k) & np.isin(z["grp"], mc(g)) & z["is_ctrl"]
    if s.sum() < 2 or c.sum() < 2:
        print(k, g, "too few metacells", s.sum(), c.sum(), flush=True); continue
    idx = np.where(s | c)[0]; cnt = X[idx]
    keep = cnt.sum(0) >= 10
    meta = pd.DataFrame({"condition": np.where(s[idx], "stim", "ctrl")}, index=z["metacells"][idx])
    dds = DeseqDataSet(counts=pd.DataFrame(cnt[:, keep], index=meta.index, columns=feats[keep].astype(str)), metadata=meta,
                       design="~condition", refit_cooks=True, inference=DefaultInference(n_cpus=4), quiet=True)
    dds.fit_size_factors(fit_type="poscounts"); dds.deseq2()
    st = DeseqStats(dds, contrast=["condition", "stim", "ctrl"], inference=DefaultInference(n_cpus=4), quiet=True); st.summary()
    r = st.results_df.reset_index().rename(columns={"index": "feature"})
    r.insert(0, "group", g); r.insert(0, "cls", k); r["n_stim_metacells"] = int(s.sum()); r["n_ctrl_metacells"] = int(c.sum())
    out.append(r)
    sig = (r.padj < 0.05) & (r.log2FoldChange.abs() > 1)
    print(k, g, f"stim {s.sum()} ctrl {c.sum()} tested {len(r)} significant {sig.sum()}", flush=True)
pd.concat(out).to_csv(f"{B}/stim_de/de_{mod}_{d}{SUF}.tsv.gz", sep="\t", index=False, float_format="%.5g")
