"""Clean NeurIPSBMMC pseudobulk records for the fold-3 Bolero vs Scooby comparison.

Rules (user's standard):
  - a pseudobulk contains metacells of ONE subclass only (no cross-label mixing)
  - pseudobulks are a PARTITION of the kept metacells: no metacell is in two pseudobulks
Metacell filter:
  - subclass purity >= 0.9 (majority subclass of its cells)
  - >= 50% of its cells are in Scooby's 63,683-cell set (Scooby dropped ~5.5k QC cells spread over all types)
  - majority subclass is not Other_Myeloid (absent from Scooby)
Partition, per subclass: repeatedly take the unassigned metacell farthest from the centroid of the unassigned ones as a
seed, add the nearest unassigned metacells (30-d PMultiVI embedding) until the summed fragments reach 5e6; a final
remainder below 5e6 is merged into the pseudobulk whose centroid is nearest. A subclass whose total is below 5e6
becomes one pseudobulk if it has >= 2e6 fragments, otherwise it is dropped.
Record fields follow Bolero's format; embedding = MEAN of member metacell embeddings (not a single prototype),
embedding_multi = member embeddings padded to 128, sample_weight = 1/sqrt(n pseudobulks of the subclass), normalised.
Outputs: records_clean.cov5000000.joblib, records_author.cov5000000.joblib (author's records, unchanged), summary tsv.
"""
import joblib, numpy as np, pandas as pd

SN = "__BENCH_ROOT__/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
OUT = "__BENCH_ROOT__/bmmc_fold3"
PRE = "NeurIPSBMMC.MetaCell"
TARGET, MINSINGLE = 5_000_000, 2_000_000


def pad(emb, n=128):
    out = np.zeros((n, emb.shape[1]), np.float32); k = min(n, len(emb)); out[:k] = emb[:k]; return out


def partition(mcs, E, F):
    left = list(mcs); groups = []
    while left:
        Z = E.loc[left].values; cen = Z.mean(0)
        seed = left[int(np.argmax(((Z - cen) ** 2).sum(1)))]
        d = ((E.loc[left].values - E.loc[seed].values) ** 2).sum(1)
        order = [left[i] for i in np.argsort(d)]
        g, tot = [], 0
        for m in order:
            g.append(m); tot += F[m]
            if tot >= TARGET: break
        if tot < TARGET and groups:                      # remainder: merge into the nearest pseudobulk
            gc = E.loc[g].values.mean(0)
            j = int(np.argmin([((E.loc[h].values.mean(0) - gc) ** 2).sum() for h in groups]))
            groups[j] += g
        else:
            groups.append(g)
        left = [m for m in left if m not in set(g)]
    return groups


def main():
    f = joblib.load(f"{SN}/pseudobulk/condition/NeurIPSBMMC/pseudobulk_records_and_cond.cov5000000.joblib")
    joblib.dump(f, f"{OUT}/records_author.cov5000000.joblib")
    E, F = f["meta_cell_emb"], f["meta_cell_n_frags"]
    c = pd.read_pickle(f"{OUT}/cells.pkl")
    g = c.groupby("mc")
    maj = g["sub"].agg(lambda x: x.value_counts().index[0]); pur = g["sub"].agg(lambda x: x.value_counts(normalize=True).iloc[0])
    insc = g.in_scooby.mean()
    keep = maj.index[(pur >= 0.9) & (insc >= 0.5) & (maj != "Other_Myeloid")]
    keep = [m for m in keep if m in E.index]
    print(f"metacells kept {len(keep)} / {len(E)}")
    recs, annot, rows = {}, {}, []
    for s, mcs in pd.Series(keep, index=keep).groupby(maj.loc[keep]):
        mcs = list(mcs); tot = F.loc[mcs].sum()
        if tot < MINSINGLE:
            rows.append(dict(subclass=s, metacells=len(mcs), frags_M=tot / 1e6, pseudobulks=0, note="dropped (< 2M fragments)")); continue
        groups = partition(mcs, E, F) if tot >= TARGET else [mcs]
        for i, grp in enumerate(groups):
            pid = f"{s}-pb{i}"; nf = int(F.loc[grp].sum())
            recs[pid] = {"cluster_ids": {PRE: list(grp)}, "n_frags": {PRE: nf}, "cov_scale": {PRE: float(np.log2(nf / TARGET))},
                         "embedding": E.loc[grp].values.mean(0).astype(np.float32), "embedding_multi": pad(E.loc[grp].values.astype(np.float32)),
                         "sample_weight": 1.0}
            annot[pid] = {"subclass": s, "Inference": True}
        nfs = [F.loc[h].sum() / 1e6 for h in groups]
        rows.append(dict(subclass=s, metacells=len(mcs), frags_M=round(tot / 1e6, 1), pseudobulks=len(groups),
                         frags_per_pb_M=f"{min(nfs):.1f}-{max(nfs):.1f}", note=""))
    # disjointness check
    allm = [m for r in recs.values() for m in r["cluster_ids"][PRE]]
    assert len(allm) == len(set(allm)), "metacell reused"
    npb = pd.Series([a["subclass"] for a in annot.values()]).value_counts()
    w = 1 / np.sqrt(npb); w /= w.sum()
    for pid, a in annot.items(): recs[pid]["sample_weight"] = float(w[a["subclass"]])
    out = dict(pseudobulk_records=recs, meta_cell_emb=E.loc[keep], meta_cell_n_frags=F.loc[keep], target_cov=TARGET,
               condition_to_related_pseudobulk={}, condition_emb={}, condition_terms={}, ensemble_whitelist=list(keep),
               pseudobulk_annot=pd.DataFrame(annot).T)
    joblib.dump(out, f"{OUT}/records_clean.cov5000000.joblib")
    t = pd.DataFrame(rows); t.to_csv(f"{OUT}/records_clean_summary.tsv", sep="\t", index=False)
    print(t.to_string(index=False)); print("pseudobulks", len(recs), "| author records", len(f["pseudobulk_records"]))


if __name__ == "__main__":
    main()
