"""Step 1 (needs the API key): list AG2's conditions and map Scooby's 21 cell types to bone-marrow conditions.

Writes
  conditions_human.tsv      every human reference condition with the imputation mode of each output type
  observed_bone_marrow.tsv  the observed single-cell tracks of the bone-marrow conditions (which dataset / protocol)
  celltype_map.tsv          cell type -> condition used by run_ag2.py (first candidate the server offers; a candidate
                            whose scATAC and scRNA were both observed in training wins over an imputed one)
Read the printed table before the full run: a cell type marked MISSING or imputed needs a decision.
"""
import pandas as pd
from alphagenome.models.v2 import dna_client
import ag2_common as C


def main():
    m = C.client("FOLD_1")
    con = m.supported_conditions(dna_client.Organism.HOMO_SAPIENS); con.to_csv(f"{C.R}/conditions_human.tsv", sep="\t", index=False)
    bm = con[con.condition.str.contains(C.BONE_MARROW)]
    print(f"{len(con)} human conditions, {len(bm)} in bone marrow ({C.BONE_MARROW})")
    cols = [c for c in ("sc_atac", "sc_gene_expression") if c in con.columns]
    print(bm[["condition", "biosample_name"] + cols].to_string(index=False))
    try:
        ob = m.observed_metadata(dna_client.Organism.HOMO_SAPIENS).concatenate()
        key = "biosample_curie" if "biosample_curie" in ob.columns else "name"
        ob = ob[ob[key].astype(str).str.contains(C.BONE_MARROW) & ob.output_type.astype(str).str.contains("SC_")]
        ob.to_csv(f"{C.R}/observed_bone_marrow.tsv", sep="\t", index=False)
        show = [c for c in ("output_type", "Assay title", "suspension_type", "data_pipeline", "paper_doi") if c in ob.columns]
        print("\nobserved single-cell tracks in bone marrow, by protocol / source:")
        print(ob.groupby(show, dropna=False).size().rename("n_tracks").reset_index().to_string(index=False))
    except Exception as e:                                  # metadata layout may differ; the mapping does not need it
        print("observed_metadata not summarised:", repr(e))
    have = bm.set_index("condition"); rows = []
    for ct, cand in C.CANDIDATES.items():
        hits = [f"{C.BONE_MARROW}_{cl}" for cl in cand if f"{C.BONE_MARROW}_{cl}" in have.index]
        full = [h for h in hits if all(have.loc[h, c] == "observed" for c in cols)]
        pick = (full or hits or [None])[0]
        rows.append(dict(celltype=ct, condition=pick or "MISSING", biosample_name=have.loc[pick, "biosample_name"] if pick else "",
                         **{c: (have.loc[pick, c] if pick else "") for c in cols}, candidates_offered=",".join(hits)))
    t = pd.DataFrame(rows); t.to_csv(f"{C.R}/celltype_map.tsv", sep="\t", index=False)
    print("\ncell-type map (celltype_map.tsv):"); print(t.to_string(index=False))
    bad = t[(t.condition == "MISSING") | (t[cols] != "observed").any(axis=1)]
    print(f"\n{len(t) - len(bad)} of {len(t)} cell types map to a condition with observed scATAC and scRNA; to check: {list(bad.celltype)}")


if __name__ == "__main__":
    main()
