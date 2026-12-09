"""Request plan for AlphaGenome 2 on the fold-3 benchmark (no API key needed).

AG2 takes a 1,048,576-bp input and predicts one condition per call. The AG2 paper scores features inside the
central 196,608 bp of the input (to avoid sequence-edge effects), so:
  peaks  the 13,012 fold-3 S peaks are packed greedily into groups whose midpoints span < CROP_P (196,608 bp);
         each group gets one 1 Mb window centred on the group.
  genes  the fold-3 genes scored in the benchmark (Scooby test genes that are fold 3 in Bolero's table). A gene is read
         from the existing peak window that leaves the largest margin between the gene body and the window edges, if the
         whole gene lies in the central CROP_G (524,288 bp) of that window. The other genes are packed into extra
         gene-only windows (group span <= SPAN_G); a gene longer than SPAN_G gets its own window centred on the gene.
Gene bodies are GENCODE v32 gene records (the annotation Scooby and the benchmark use); AG2 reports GENCODE v46 genes,
matched by Ensembl id without version.
Outputs: windows.tsv (wid, Chromosome, Start, End, atac[0/1], n_peaks, n_genes), peak_assign.tsv (pid -> wid),
gene_assign.tsv (gene_id -> wid, gene body, margin).
"""
import os, gzip, numpy as np, pandas as pd

B = "__BENCH_ROOT__"; SB = f"{B}/scooby_bench"; OUT = os.environ.get("AG2_ROOT", f"{B}/ag2_bench")
SETS = os.environ.get("BENCH_SETS", f"{SB}/sets"); FOLD = os.environ.get("BENCH_FOLD", "3")   # fold 4: AG2_ROOT=fold4/ag2 BENCH_SETS=fold4/sets BENCH_FOLD=4
L = 1 << 20; HALF = L // 2
CROP_P, CROP_G, SPAN_G = 196_608, 524_288, 393_216


def window(chrom, centre, size):
    s = int(centre) - HALF; s = max(0, min(s, size[chrom] - L)); return s, s + L


def main():
    size = pd.read_csv(f"{SB}/data/scooby_training_data/genome_human.fa.fai", sep="\t", header=None, index_col=0)[1].to_dict()
    PK = pd.read_csv(f"{SETS}/peaks.tsv", sep="\t"); S = PK[PK.set == "S"].copy(); S["mid"] = (S.Start + S.End) // 2
    wins, pa = [], []
    for c, d in S.sort_values("mid").groupby("Chromosome", sort=False):
        mid, pid = d.mid.values, d.pid.values; i = 0
        while i < len(mid):
            j = int(np.searchsorted(mid, mid[i] + CROP_P, side="left"))
            s, e = window(c, (mid[i] + mid[j - 1]) // 2, size)
            wid = len(wins); wins.append(dict(wid=wid, Chromosome=c, Start=s, End=e, atac=1, n_peaks=j - i))
            pa += [(int(p), wid) for p in pid[i:j]]; i = j
    W = pd.DataFrame(wins); n_peak_windows = len(W)

    G = pd.read_pickle(f"{SETS}/genes.pkl"); G = G[(G.set == "S") & (G.bolero_fold.astype(str) == FOLD)]
    want = set(G.gene_id); body = {}
    with gzip.open(f"{SB}/data/gencode.v32.annotation.gtf.gz", "rt") as f:
        for ln in f:
            if ln[0] == "#": continue
            p = ln.split("\t", 9)
            if p[2] != "gene": continue
            gid = p[8].split('gene_id "', 1)[1].split('"', 1)[0].split(".")[0]
            if gid in want and gid not in body: body[gid] = (p[0], int(p[3]) - 1, int(p[4]), p[6])
    miss = want - set(body); print("genes", len(want), "found in GENCODE v32", len(body), "missing", len(miss))
    g = pd.DataFrame([(k, *v) for k, v in body.items()], columns=["gene_id", "Chromosome", "gStart", "gEnd", "Strand"])
    g["len"] = g.gEnd - g.gStart; g["wid"] = -1; g["margin"] = -1
    for c, d in g.groupby("Chromosome"):
        w = W[W.Chromosome == c]
        if not len(w): continue
        ws, we, wi = w.Start.values, w.End.values, w.wid.values
        for k, r in d.iterrows():
            m = np.minimum(r.gStart - ws, we - r.gEnd); b = int(np.argmax(m))
            if m[b] >= (L - CROP_G) // 2: g.loc[k, ["wid", "margin"]] = wi[b], m[b]
    wins = W.to_dict("records")
    for c, d in g[g.wid < 0].sort_values("gStart").groupby("Chromosome", sort=False):
        idx, st, en = list(d.index), d.gStart.values, d.gEnd.values; i = 0
        while i < len(idx):
            j, hi = i + 1, en[i]
            while j < len(idx) and max(hi, en[j]) - st[i] <= SPAN_G: hi = max(hi, en[j]); j += 1
            s, e = window(c, (st[i] + hi) // 2, size); wid = len(wins)
            wins.append(dict(wid=wid, Chromosome=c, Start=s, End=e, atac=0, n_peaks=0))
            for k in range(i, j): g.loc[idx[k], ["wid", "margin"]] = wid, min(st[k] - s, e - en[k])
            i = j
    W = pd.DataFrame(wins); W["n_genes"] = W.wid.map(g.wid.value_counts()).fillna(0).astype(int)
    W.to_csv(f"{OUT}/windows.tsv", sep="\t", index=False)
    pd.DataFrame(pa, columns=["pid", "wid"]).to_csv(f"{OUT}/peak_assign.tsv", sep="\t", index=False)
    g.to_csv(f"{OUT}/gene_assign.tsv", sep="\t", index=False)
    print("windows", len(W), "= peak windows", n_peak_windows, "+ gene-only windows", len(W) - n_peak_windows)
    print("peaks", len(pa), "| genes", len(g), "in peak windows", int((g.wid < n_peak_windows).sum()), "| genes not fully inside their window (margin < 0)", int((g.margin < 0).sum()),
          "| genes longer than 1 Mb", int((g.len > L).sum()))
    print("requests for 21 conditions:", len(W) * 21)


if __name__ == "__main__":
    main()
