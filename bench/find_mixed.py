"""Pseudobulks that mix control and stimulated material.
A metacell is 'ctrl-side' if it appears only in control pseudobulks and carries no stimulated-group
token in its name; 'stim-side' if it appears only in stimulated pseudobulks and carries no control
token; otherwise ambiguous. A pseudobulk is CLEAN if all its metacells are on its own side."""
import joblib, pandas as pd
from prep_stim import SNAP, CTRL
rows = []
for d in ["KA", "EE", "MultipleSclerosis", "Fear", "Stress"]:
    f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
    a = f["pseudobulk_annot"]; g = a.columns[1]; pre = f"{d}.MetaCell"
    ctl = a[g].isin(CTRL[d])
    mcs = {p: f["pseudobulk_records"][p]["cluster_ids"][pre] for p in a.index}
    inC = {m for p in a.index[ctl] for m in mcs[p]}; inS = {m for p in a.index[~ctl] for m in mcs[p]}
    sg, cg = set(a.loc[~ctl, g]), set(CTRL[d])
    cside = {m for m in inC - inS if not any(f"+{s}+" in m for s in sg)}
    sside = {m for m in inS - inC if not any(f"+{s}+" in m for s in cg)}
    mixed = [p for p in a.index if not set(mcs[p]) <= (cside if ctl[p] else sside)]
    open(f"{d}_mixed_pb.txt", "w").write("\n".join(mixed))
    rows.append({"dataset": d, "pseudobulks": len(a), "mixed": len(mixed),
                 "mixed_ctrl": int(ctl[mixed].sum()), "mixed_stim": int((~ctl[mixed]).sum())})
t = pd.DataFrame(rows); t["frac"] = (t.mixed / t.pseudobulks).round(3); print(t.to_string(index=False))
