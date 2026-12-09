"""Paper mode -> the stim_atac/score.py prediction format, so the unchanged pipeline scores it.

For each canonical stimulated pseudobulk u, column u = mean CPM over u's matched control pseudobulks (ctrl_pred) at the
HIGH AP-1 value; column c (each control pseudobulk) = c at the LOW AP-1 value. The pipeline's a1 is then the AP-1-high
control, a2 the AP-1-low control, and its predicted LFC log2((a1+1)/(a2+1)) the paper's "predicted AP-1 effect" made
on the matched control. Dial pairs default to the paper's Methods (Fear -1.5/+8, novel environment = EE -1.5/+5,
Stress -3/+1; KA and MS are not in the paper and get -1.5/+5).
usage: convert_paper.py OUTTAG [D=lo,hi ...]
"""
import sys, glob, os, numpy as np, pandas as pd
B = "__BENCH_ROOT__"
OUT = os.environ.get("AP1_OUT", f"{B}/stim_ap1/out")      # where the runs are (stim_ap1/rna/out for RNA)
PRED = os.environ.get("AP1_PRED", f"{B}/stim_ap1/pred")   # where the score-format predictions go
DIAL = {"Fear": (-1.5, 8), "EE": (-1.5, 5), "Stress": (-3, 1), "KA": (-1.5, 5), "MultipleSclerosis": (-1.5, 5)}


def load_dial(d, v, src="paper"):
    parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{OUT}/{src}/{d}_{v:g}_*.npz"))]
    if not parts:
        return None
    names = [n.split("@")[0] for p in parts for n in p["names"]]
    return pd.DataFrame(np.concatenate([p["pred"] for p in parts], 1), index=parts[0]["gene_id"], columns=names)


def main(tag, dial):
    """tag 'paper' reads out/paper (DNA-only); 'paperref' reads out/paperref (same states, reference track on)"""
    src = "paperref" if tag.startswith("paperref") else "paper"
    out = f"{PRED}/{tag}"; os.makedirs(out, exist_ok=True)
    for d, (lo, hi) in dial.items():
        L, H = load_dial(d, lo, src), load_dial(d, hi, src)
        if L is None or H is None:
            print(d, "missing dial", lo, hi); continue
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units_canon.tsv", sep="\t", keep_default_na=False)
        ctrl = sorted({q for s in U.ctrl_pred for q in s.split("|")})
        assert set(ctrl) <= set(L.columns) and set(ctrl) <= set(H.columns), d
        cols = {u.pseudobulk: H[u.ctrl_pred.split("|")].mean(1).values for u in U.itertuples()}
        cols.update({c: L[c].values for c in ctrl})
        np.savez(f"{out}/{d}_0.npz", gene_id=L.index.values, names=np.array(list(cols)), pred=np.stack(list(cols.values()), 1).astype(np.float32))
        print(tag, d, f"low {lo:g} high {hi:g}", len(U), "stim,", len(ctrl), "ctrl", flush=True)


def measured(tag="pooled"):
    """Measured-dial arm -> score format: column u = mean over u's controls of control@(unit's stimulated AP-1 median);
    column c = control c at its own AP-1 score (our-mode run). Only the AP-1 input differs between a1 and a2."""
    out = f"{PRED}/measured_{tag}"; os.makedirs(out, exist_ok=True)
    for d in DIAL:
        fs = sorted(glob.glob(f"{OUT}/measured_{tag}/{d}_*.npz")); fo = sorted(glob.glob(f"{OUT}/ours_{tag.replace('_dna', '')}{'_dna' if tag.endswith('_dna') else ''}/{d}_*.npz"))
        if not fs or (not fo and not os.environ.get("MEASURED_NO_OURS")):
            print(d, "missing"); continue
        P = [np.load(f, allow_pickle=True) for f in fs]
        Mx = pd.DataFrame(np.concatenate([p["pred"] for p in P], 1), index=P[0]["gene_id"], columns=np.concatenate([p["names"] for p in P]))
        if fo:
            O = [np.load(f, allow_pickle=True) for f in fo]
            Ox = pd.DataFrame(np.concatenate([p["pred"] for p in O], 1), index=O[0]["gene_id"], columns=np.concatenate([p["names"] for p in O]))
        else:   # MEASURED_NO_OURS: no own-AP-1 control runs (RNA); control columns = the control at the stimulated AP-1.
                # Valid for panel a (prediction for the stimulated pseudobulk vs observed); NOT for the predicted LFC (panel b).
            Ox = pd.DataFrame({c.split("@")[0]: Mx[c].values for c in Mx.columns}, index=Mx.index)
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units_canon.tsv", sep="\t", keep_default_na=False)
        cols = {u.pseudobulk: Mx[[f"{c}@{u.cls}|{u.group}" for c in u.ctrl_pred.split("|")]].mean(1).values for u in U.itertuples()}
        ctrl = sorted({q for s_ in U.ctrl_pred for q in s_.split("|")})
        cols.update({c: Ox.loc[Mx.index, c].values for c in ctrl})
        np.savez(f"{out}/{d}_0.npz", gene_id=Mx.index.values, names=np.array(list(cols)), pred=np.stack(list(cols.values()), 1).astype(np.float32))
        print("measured", d, len(U), "stim,", len(ctrl), "ctrl", flush=True)


def embonly(tag="pooled"):
    """Embedding-only arm -> score format: column u = stimulated pseudobulk u with its own cell input and AP-1 held at
    its controls' median score; column c = control c at its own score (our-mode run). a1 and a2 differ by the cell
    input only (AP-1 differs by the controls' spread around their median)."""
    out = f"{PRED}/embonly_{tag}"; os.makedirs(out, exist_ok=True)
    for d in DIAL:
        fs = sorted(glob.glob(f"{OUT}/embonly_{tag}/{d}_*.npz")); fo = sorted(glob.glob(f"{OUT}/ours_{tag}/{d}_*.npz"))
        if not fs or not fo:
            print(d, "missing"); continue
        E = [np.load(f, allow_pickle=True) for f in fs]; O = [np.load(f, allow_pickle=True) for f in fo]
        Ex = pd.DataFrame(np.concatenate([p["pred"] for p in E], 1), index=E[0]["gene_id"], columns=np.concatenate([p["names"] for p in E]))
        Ox = pd.DataFrame(np.concatenate([p["pred"] for p in O], 1), index=O[0]["gene_id"], columns=np.concatenate([p["names"] for p in O]))
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units_canon.tsv", sep="\t", keep_default_na=False)
        ctrl = sorted({q for s_ in U.ctrl_pred for q in s_.split("|")})
        cols = {p: Ex[p].values for p in U.pseudobulk}
        cols.update({c: Ox.loc[Ex.index, c].values for c in ctrl})
        np.savez(f"{out}/{d}_0.npz", gene_id=Ex.index.values, names=np.array(list(cols)), pred=np.stack(list(cols.values()), 1).astype(np.float32))
        print("embonly", d, len(U), "stim,", len(ctrl), "ctrl", flush=True)


def stimpaper(tag="pooled"):
    """Stimulated embedding + the paper's high AP-1 -> score format: column u = stimulated pseudobulk u with its own cell
    input at the paper's high dial value; column c = control c at its own score (our-mode run)."""
    out = f"{PRED}/stimpaper_{tag}"; os.makedirs(out, exist_ok=True)
    for d in DIAL:
        fs = sorted(glob.glob(f"{OUT}/stimpaper_{tag}/{d}_*.npz")); fo = sorted(glob.glob(f"{OUT}/ours_{tag}/{d}_*.npz"))
        if not fs or not fo:
            print(d, "missing"); continue
        E = [np.load(f, allow_pickle=True) for f in fs]; O = [np.load(f, allow_pickle=True) for f in fo]
        Ex = pd.DataFrame(np.concatenate([p["pred"] for p in E], 1), index=E[0]["gene_id"], columns=np.concatenate([p["names"] for p in E]))
        Ox = pd.DataFrame(np.concatenate([p["pred"] for p in O], 1), index=O[0]["gene_id"], columns=np.concatenate([p["names"] for p in O]))
        U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units_canon.tsv", sep="\t", keep_default_na=False)
        ctrl = sorted({q for s_ in U.ctrl_pred for q in s_.split("|")})
        cols = {p: Ex[p].values for p in U.pseudobulk}
        cols.update({c: Ox.loc[Ex.index, c].values for c in ctrl})
        np.savez(f"{out}/{d}_0.npz", gene_id=Ex.index.values, names=np.array(list(cols)), pred=np.stack(list(cols.values()), 1).astype(np.float32))
        print("stimpaper", d, len(U), "stim,", len(ctrl), "ctrl", flush=True)



def random_arms(tag="pooled", arms=("randctrl", "randstim")):
    """Random-AP-1 arms -> score format (one draw per stimulated pseudobulk, uniform on the paper's grid [-3, 8],
    ap1_random_draws.tsv). randctrl: column u = mean over u's controls of control@(u's random AP-1); randstim: column u =
    stimulated pseudobulk u with its own cell input at u's random AP-1. Control columns c = control c at its own score."""
    for arm in arms:
        out = f"{PRED}/{arm}_{tag}"; os.makedirs(out, exist_ok=True)
        for d in DIAL:
            fs = sorted(glob.glob(f"{OUT}/{arm}_{tag}/{d}_*.npz")); fo = sorted(glob.glob(f"{OUT}/ours_{tag}/{d}_*.npz"))
            if not fs or not fo:
                print(arm, d, "missing"); continue
            E = [np.load(f, allow_pickle=True) for f in fs]; O = [np.load(f, allow_pickle=True) for f in fo]
            Ex = pd.DataFrame(np.concatenate([p["pred"] for p in E], 1), index=E[0]["gene_id"], columns=np.concatenate([p["names"] for p in E]))
            Ox = pd.DataFrame(np.concatenate([p["pred"] for p in O], 1), index=O[0]["gene_id"], columns=np.concatenate([p["names"] for p in O]))
            U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units_canon.tsv", sep="\t", keep_default_na=False)
            ctrl = sorted({q for s_ in U.ctrl_pred for q in s_.split("|")})
            if arm.endswith("ctrl"):
                cols = {u.pseudobulk: Ex[[f"{c}@{u.pseudobulk}" for c in u.ctrl_pred.split("|")]].mean(1).values for u in U.itertuples()}
            else:
                cols = {p: Ex[p].values for p in U.pseudobulk}
            cols.update({c: Ox.loc[Ex.index, c].values for c in ctrl})
            np.savez(f"{out}/{d}_0.npz", gene_id=Ex.index.values, names=np.array(list(cols)), pred=np.stack(list(cols.values()), 1).astype(np.float32))
            print(arm, tag, d, len(U), "stim,", len(ctrl), "ctrl", flush=True)


def unit_arms(tag="pooled", arms=("shufctrl", "randctrl", "shufstim", "randstim")):
    """RNA null arms. *ctrl: one AP-1 value per unit (states c@cls|group, as the measured arm): column u = mean over u's
    controls; *stim: column u = stimulated pseudobulk u at its own value. Control columns c = control c at its own score.
    Arms without outputs are skipped."""
    for arm in arms:
        out = f"{PRED}/{arm}_{tag}"
        for d in DIAL:
            fs = sorted(glob.glob(f"{OUT}/{arm}_{tag}/{d}_*.npz")); fo = sorted(glob.glob(f"{OUT}/ours_{tag}/{d}_*.npz"))
            if not fs or not fo:
                print(arm, tag, d, "missing"); continue
            E = [np.load(f, allow_pickle=True) for f in fs]; O = [np.load(f, allow_pickle=True) for f in fo]
            Ex = pd.DataFrame(np.concatenate([p["pred"] for p in E], 1), index=E[0]["gene_id"], columns=np.concatenate([p["names"] for p in E]))
            Ox = pd.DataFrame(np.concatenate([p["pred"] for p in O], 1), index=O[0]["gene_id"], columns=np.concatenate([p["names"] for p in O]))
            U = pd.read_csv(f"{B}/stim_rna/sets/{d}_units_canon.tsv", sep="\t", keep_default_na=False)
            ctrl = sorted({q for s_ in U.ctrl_pred for q in s_.split("|")})
            need = [f"{c}@{u.cls}|{u.group}" for u in U.itertuples() for c in u.ctrl_pred.split("|")] if arm.endswith("ctrl") else list(U.pseudobulk)
            if not set(need) <= set(Ex.columns) or not set(ctrl) <= set(Ox.columns):
                print(arm, tag, d, "incomplete:", len(set(need) - set(Ex.columns)), "states missing"); continue
            if arm.endswith("ctrl"):
                cols = {u.pseudobulk: Ex[[f"{c}@{u.cls}|{u.group}" for c in u.ctrl_pred.split("|")]].mean(1).values for u in U.itertuples()}
            else:
                cols = {p: Ex[p].values for p in U.pseudobulk}
            cols.update({c: Ox.loc[Ex.index, c].values for c in ctrl})
            os.makedirs(out, exist_ok=True)
            np.savez(f"{out}/{d}_0.npz", gene_id=Ex.index.values, names=np.array(list(cols)), pred=np.stack(list(cols.values()), 1).astype(np.float32))
            print(arm, tag, d, len(U), "stim,", len(ctrl), "ctrl", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "measured":                         # optional tag: pooled (default) or pooled_dna
        measured(*sys.argv[2:3]); sys.exit()
    if sys.argv[1] == "embonly":
        embonly(*sys.argv[2:3]); sys.exit()
    if sys.argv[1] == "stimpaper":
        stimpaper(*sys.argv[2:3]); sys.exit()
    if sys.argv[1] == "random":
        random_arms(*sys.argv[2:3]); sys.exit()
    if sys.argv[1] == "unit":                             # RNA null arms (unit-level control arms)
        unit_arms(*sys.argv[2:3]); sys.exit()
    if sys.argv[1] == "shuffle":                          # measured AP-1 shuffled within dataset (ap1_shuffled.tsv)
        random_arms(*sys.argv[2:3], arms=("shufctrl", "shufstim")); sys.exit()
    dial = dict(DIAL)
    for a in sys.argv[2:]:
        d, v = a.split("="); dial[d] = tuple(float(x) for x in v.split(","))
    main(sys.argv[1], dial)
