"""Held-out stimulated pseudobulks of the five activity datasets: Bolero gene head vs copying the matched control.

2x2 design (rows: control / stimulated state; columns: training-fold genes / held-out genes):
  train  genes whose DNA and control expression were in training: only the stimulated state is new
  test   held-out genes (Bolero fold1): DNA and state both new
Units: 779 metacell-disjoint stimulated pseudobulks with a matched control class (prep.py).

Panel a, per pseudobulk, all over the same genes against the observed stimulated profile (log1p CPM):
  a1  Bolero given the stimulated pseudobulk's cell-state embedding
  a2  Bolero given the matched control pseudobulks' embeddings (mean CPM over up to 4)
  a3  copy: observed mean CPM of all matched control pseudobulks (same dataset, cell class, control group)
  The '<D>+Control' records have no condition terms, so a1 vs a2 differ by the whole cell-state embedding.
  Paired sign tests a1 vs a3 and a1 vs a2: over pseudobulks (disjoint cells) and over (dataset, class, group) units.
Panel b, per pseudobulk, one point per gene:
  observed LFC  log2((CPM_stim + 1) / (mean CPM matched controls + 1))
  predicted LFC log2((a1 + 1) / (a2 + 1))  (model's own control in the denominator)
  r_all; r_DE over genes with |mean observed LFC| > 1 in the OTHER pseudobulks of the unit (disjoint cells);
  replicate r = Pearson(observed LFC, mean observed LFC of the other pseudobulks of the unit).
"""
import glob, os, joblib, numpy as np, pandas as pd, matplotlib
from scipy.stats import binomtest
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import anndata as ad

R = "__BENCH_ROOT__/stim_rna"
SNAP = "__BENCH_ROOT__/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
DS = os.environ.get("DS", "KA,EE,Fear,Stress,MultipleSclerosis").split(",")
SETS = {"train": ("_train", "out_train", "training-fold genes (only the state is new)"),
        "test": ("", "out", "held-out genes (DNA and state both new)")}
LAB = {"KA": "KA", "EE": "EE", "Fear": "Fear", "Stress": "Stress", "MultipleSclerosis": "MS"}
COLD = {"KA": "#E8878C", "EE": "#3FC8B2", "Fear": "#E0A44C", "Stress": "#5E87C9", "MultipleSclerosis": "#A58BD6"}
EXPR = 20.0                      # 'expressed' = matched-control mean >= 20 CPM (~30 UMI per pseudobulk)
CA = {"a1": "#9B8AE0", "a2": "#9B9A97", "a3": "#3FC8B2"}
TXT, GRID = "#D4D4D4", "#77828F"
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT,
                     "axes.edgecolor": GRID, "font.size": 10, "savefig.transparent": True})
BOX = dict(boxstyle="round,pad=0.3", facecolor="#1E242B", alpha=0.85, edgecolor="none")


def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def load(d, which):
    suf, out, _ = SETS[which]
    UNITS = os.environ.get("UNITS", "")
    U = pd.read_csv(f"{R}/sets/{d}_units{UNITS}.tsv", sep="\t", keep_default_na=False)
    T = np.load(f"{R}/sets/{d}_truth{suf}.npz", allow_pickle=True)
    if UNITS:                                   # canonical list: rows align to the truth arrays via orig_row; copy = mean over the canonical controls
        U.index = U.orig_row.values
        gd_ = pd.read_feather(f"{SNAP}/gene_data/{d}+None.cond_pseudobulk.log1pCPM.feather")
        if not isinstance(gd_.index[0], str): gd_ = gd_.set_index(gd_.columns[0])
        genes_ = np.asarray(T["genes"]); cols_ = [g for g in genes_ if g in gd_.columns]
        C_ = np.full((len(T["copy"]), len(genes_)), np.nan)
        for i, u in U.iterrows():
            ids = [q for q in u.ctrl_all.split("|") if q in gd_.index]
            C_[i] = np.log1p(np.expm1(gd_.loc[ids, genes_].values.astype(np.float64)).mean(0))
        T = dict(T); T["copy"] = C_
    pdir = os.environ.get("PRED_DIR") or f"{R}/{out}"            # PRED_DIR: score another model's predictions
    parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{pdir}/{d}_*.npz"))]
    if not parts:
        return None
    genes = parts[0]["gene_id"]
    pred = pd.DataFrame(np.concatenate([p["pred"] for p in parts], 1), index=genes,
                        columns=np.concatenate([p["names"] for p in parts])).loc[T["genes"]]
    return U, T, pred


def score_set(which):
    rows, store = [], {}
    for d in DS:
        x = load(d, which)
        if x is None:
            continue
        U, T, pred = x
        Y, C = T["truth"].astype(np.float64), T["copy"].astype(np.float64)
        gd = pd.read_feather(f"{SNAP}/gene_data/{d}+None.cond_pseudobulk.log1pCPM.feather")
        halves = {}
        for i, u in U.iterrows():
            ctrl = [q for q in u.ctrl_pred.split("|") if q in pred.columns]
            if u.pseudobulk not in pred.columns or not ctrl:
                continue
            ps, pc = np.clip(pred[u.pseudobulk].values, 0, None), np.clip(pred[ctrl].values, 0, None).mean(1)
            y = Y[i]; obs = np.log2((np.expm1(y) + 1) / (np.expm1(C[i]) + 1)); prd = np.log2((ps + 1) / (pc + 1))
            key = (u.cls, u.group)
            if key not in halves:                       # one random split of the unit's controls, shared by its pseudobulks
                h = np.random.default_rng(len(halves)).permutation(u.ctrl_all.split("|"))
                cpm = lambda ids: np.expm1(gd.loc[list(ids), T["genes"]].values.astype(np.float64)).mean(0)
                halves[key] = (cpm(h[: max(1, len(h) // 2)]), cpm(h[max(1, len(h) // 2):]) if len(h) > 1 else None)
            cA, cB = halves[key]
            expr = np.expm1(C[i]) >= EXPR
            rows.append(dict(dataset=d, pseudobulk=u.pseudobulk, cls=u.cls, group=u.group, unit=f"{d}|{u.cls}|{u.group}",
                             r_a1=corr(np.log1p(ps), y), r_a2=corr(np.log1p(pc), y), r_a3=corr(C[i], y),
                             r_lfc_all=corr(prd, obs), r_lfc_expr=corr(prd[expr], obs[expr]), n_expr=int(expr.sum())))
            s_cpm = np.expm1(y)
            gd_ctrl = None
            store[(d, u.pseudobulk)] = dict(y=y, a1=np.log1p(ps), a2=np.log1p(pc), a3=C[i], obs=obs, prd=prd, genes=T["genes"],
                                            s_cpm=np.expm1(y), c_all=np.expm1(C[i]), ps=ps, pc=pc, ctrl_ids=u.ctrl_all.split("|"),
                                            expr=expr, obsA=np.log2((s_cpm + 1) / (cA + 1)),
                                            obsB=None if cB is None else np.log2((s_cpm + 1) / (cB + 1)))
    t = pd.DataFrame(rows)
    # other pseudobulks of the unit (disjoint cells) against the other half of the controls: selection and
    # replicate reference share neither cells nor control pseudobulks with what they are compared to
    rde, rrep, rrep_e, nde = [], [], [], []
    for _, r in t.iterrows():
        others = t[(t.unit == r.unit) & (t.pseudobulk != r.pseudobulk)].pseudobulk
        s = store[(r.dataset, r.pseudobulk)]
        if len(others) == 0 or s["obsB"] is None:
            rde.append(np.nan); rrep.append(np.nan); rrep_e.append(np.nan); nde.append(0); continue
        ref = np.mean([store[(r.dataset, q)]["obsB"] for q in others], 0); de = np.abs(ref) > 1
        rde.append(corr(s["prd"][de], s["obsA"][de]) if de.sum() >= 10 else np.nan); nde.append(int(de.sum()))
        rrep.append(corr(ref, s["obsA"])); e = s["expr"]; rrep_e.append(corr(ref[e], s["obsA"][e]))
    t["r_lfc_de"], t["r_replicate"], t["r_replicate_expr"], t["n_de"] = rde, rrep, rrep_e, nde
    t["gene_set"] = which
    return t, store


def unit_level(t, store, which, nsplit=20):
    """Pool each unit's metacell-disjoint pseudobulks: pseudobulk-specific sub-state differences average out and
    the shared stimulation response remains. Ceiling: split the unit's pseudobulks AND its controls into halves,
    r between the two half-unit LFCs, Spearman-Brown corrected; a perfect model reaches sqrt(ceiling)."""
    rows = []
    gds = {}
    for unit, tu in t[t.gene_set == which].groupby("unit"):
        d = tu.dataset.iloc[0]; ps_ = list(tu.pseudobulk)
        v = [store[(d, p)] for p in ps_]
        expr = v[0]["expr"]
        S = np.stack([x["s_cpm"] for x in v]); Pst = np.stack([x["ps"] for x in v])
        obs = np.log2((S.mean(0) + 1) / (v[0]["c_all"] + 1)); prd = np.log2((Pst.mean(0) + 1) / (v[0]["pc"] + 1))
        row = dict(dataset=d, unit=unit, n_pseudobulks=len(ps_), r_unit=corr(prd, obs), r_unit_expr=corr(prd[expr], obs[expr]))
        if len(ps_) >= 4 and len(v[0]["ctrl_ids"]) >= 2:
            if d not in gds:
                gds[d] = pd.read_feather(f"{SNAP}/gene_data/{d}+None.cond_pseudobulk.log1pCPM.feather")
            G = np.expm1(gds[d].loc[v[0]["ctrl_ids"], v[0]["genes"]].values.astype(np.float64))
            rng = np.random.default_rng(0); ra, re = [], []
            for _ in range(nsplit):
                pi, ci = rng.permutation(len(ps_)), rng.permutation(len(G))
                h1, h2 = pi[: len(pi) // 2], pi[len(pi) // 2:]; c1, c2 = ci[: len(ci) // 2], ci[len(ci) // 2:]
                o1 = np.log2((S[h1].mean(0) + 1) / (G[c1].mean(0) + 1)); o2 = np.log2((S[h2].mean(0) + 1) / (G[c2].mean(0) + 1))
                ra.append(corr(o1, o2)); re.append(corr(o1[expr], o2[expr]))
            sb = lambda r: 2 * r / (1 + r)
            row.update(ceiling=sb(np.nanmean(ra)), ceiling_expr=sb(np.nanmean(re)))
        rows.append(row)
    u = pd.DataFrame(rows); u["gene_set"] = which
    for c in ("", "_expr"):
        if f"ceiling{c}" in u:
            u[f"frac{c}"] = np.where(u[f"ceiling{c}"] > 0, u[f"r_unit{c}"] / np.sqrt(u[f"ceiling{c}"].clip(lower=1e-9)), np.nan)
    return u


def unit_crossfit(t, store, which, nsplit=20):
    """Cross-fitted unit-level LFC. Within a unit, split its metacell-disjoint stimulated pseudobulks into H1/H2.
    C1 = the control pseudobulks Bolero was run on (ctrl_pred); C2 = the unit's other controls that share no
    metacell with C1.  model  r_cross = r(Bolero LFC from H1 embeddings vs C1 embeddings, observed LFC H2 vs C2)
                       replicate r_half = r(observed LFC H1 vs C1,           observed LFC H2 vs C2)
    Nothing pseudobulk-specific on the H1/C1 side (sub-state carried by the embeddings, control pseudobulks the
    model was trained on) can reach H2/C2, so only the shared stimulation response correlates.
    A model that knew the true response would score at least r_half."""
    rows, recs = [], {}
    for unit, tu in t[t.gene_set == which].groupby("unit"):
        d = tu.dataset.iloc[0]; ps_ = list(tu.pseudobulk)
        if len(ps_) < 4:
            continue
        if d not in recs:
            f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
            recs[d] = ({p: set(r["cluster_ids"][f"{d}.MetaCell"]) for p, r in f["pseudobulk_records"].items()},
                       pd.read_feather(f"{SNAP}/gene_data/{d}+None.cond_pseudobulk.log1pCPM.feather"))
        mc, gd = recs[d]
        v = [store[(d, p)] for p in ps_]; genes = v[0]["genes"]; expr = v[0]["expr"]
        U = pd.read_csv(f"{R}/sets/{d}_units{os.environ.get('UNITS', '')}.tsv", sep="\t", keep_default_na=False).set_index("pseudobulk")
        c1 = U.loc[ps_[0], "ctrl_pred"].split("|"); c_all = U.loc[ps_[0], "ctrl_all"].split("|")
        used = set().union(*[mc[q] for q in c1])
        c2 = [q for q in c_all if q not in c1 and not (mc[q] & used)]
        if not c2:
            continue
        cpm = lambda ids: np.expm1(gd.loc[ids, genes].values.astype(np.float64)).mean(0)
        C1, C2 = cpm(c1), cpm(c2)
        S = np.stack([x["s_cpm"] for x in v]); P = np.stack([x["ps"] for x in v]); Pc = v[0]["pc"]
        rng = np.random.default_rng(0); out = []
        for _ in range(nsplit):
            pi = rng.permutation(len(ps_)); h1, h2 = pi[: len(pi) // 2], pi[len(pi) // 2:]
            o1 = np.log2((S[h1].mean(0) + 1) / (C1 + 1)); o2 = np.log2((S[h2].mean(0) + 1) / (C2 + 1))
            m1 = np.log2((P[h1].mean(0) + 1) / (Pc + 1))
            out.append((corr(m1, o2), corr(o1, o2), corr(m1[expr], o2[expr]), corr(o1[expr], o2[expr])))
        o = np.nanmean(np.array(out), 0)
        rows.append(dict(dataset=d, unit=unit, n_pseudobulks=len(ps_), n_ctrl_c1=len(c1), n_ctrl_c2=len(c2),
                         r_cross=o[0], r_half=o[1], r_cross_expr=o[2], r_half_expr=o[3]))
    u = pd.DataFrame(rows); u["gene_set"] = which
    return u


def stats(t):
    out = []
    for which, tt in t.groupby("gene_set"):
        for d in DS + ["all"]:
            s = tt if d == "all" else tt[tt.dataset == d]
            if not len(s):
                continue
            row = dict(gene_set=which, dataset=d, n_pseudobulks=len(s), n_units=s.unit.nunique())
            for a, b in (("a1", "a3"), ("a1", "a2")):
                diff = s[f"r_{a}"] - s[f"r_{b}"]; k = int((diff > 0).sum())
                ud = s.assign(diff=diff).groupby("unit")["diff"].mean(); ku = int((ud > 0).sum())
                row.update({f"{a}>{b}_frac": k / len(s), f"{a}>{b}_p": binomtest(k, len(s)).pvalue,
                            f"{a}>{b}_units": f"{ku}/{len(ud)}", f"{a}>{b}_units_p": binomtest(ku, len(ud)).pvalue})
            row.update({c: s[c].median() for c in ("r_a1", "r_a2", "r_a3", "r_lfc_all", "r_lfc_expr", "r_lfc_de", "r_replicate", "r_replicate_expr")})
            out.append(row)
    return pd.DataFrame(out)


def fig_a_summary(t, st, which):
    s = t[t.gene_set == which]; sa = st[(st.gene_set == which) & (st.dataset == "all")].iloc[0]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.8))
    for ax, (xa, ya, xl, yl, key) in zip(axs, [("r_a3", "r_a1", "R of copying the matched control (a3)", "R of Bolero, stimulated embedding (a1)", "a1>a3"),
                                                ("r_a2", "r_a1", "R of Bolero, control embedding (a2)", "R of Bolero, stimulated embedding (a1)", "a1>a2")]):
        lo = min(s[xa].min(), s[ya].min()) - 0.005; hi = max(s[xa].max(), s[ya].max()) + 0.005
        ax.plot([lo, hi], [lo, hi], color=GRID, ls="--", lw=0.8)
        for d in DS:
            sd = s[s.dataset == d]
            if len(sd):
                f = st[(st.gene_set == which) & (st.dataset == d)].iloc[0][f"{key}_frac"]
                ax.scatter(sd[xa], sd[ya], s=9, color=COLD[d], alpha=0.75, lw=0, label=f"{LAB[d]} (n={len(sd)}; above {f:.0%})")
        ax.text(0.03, 0.97, f"above the diagonal: {sa[f'{key}_frac']:.1%} of {int(sa.n_pseudobulks)}\nsign test p = {sa[f'{key}_p']:.1e}\n"
                            f"units above: {sa[f'{key}_units']}, p = {sa[f'{key}_units_p']:.1e}",
                transform=ax.transAxes, va="top", fontsize=8.5, bbox=BOX)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.legend(loc="lower right", fontsize=7.5, frameon=False)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axs[0].set_title("Does the model beat copying the seen control?", fontsize=10)
    axs[1].set_title("Does the stimulated embedding change the prediction for the better?", fontsize=10)
    fig.suptitle(f"a  Each point is one held-out stimulated pseudobulk (metacell-disjoint) | {SETS[which][2]}", fontsize=10.5)
    fig.tight_layout(); [fig.savefig(f"{R}/figures/panel_a_{which}.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)


def fig_a_example(t, store, which, sym):
    s = t[t.gene_set == which].dropna(subset=["r_replicate"])
    r = s.sort_values("r_replicate", ascending=False).iloc[0]
    v = store[(r.dataset, r.pseudobulk)]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True)
    lo, hi = 0, max(v["y"].max(), v["a1"].max(), v["a2"].max(), v["a3"].max()) * 1.03
    for ax, (k, title) in zip(axs, [("a1", "a1  Bolero, stimulated embedding"), ("a2", "a2  Bolero, control embedding"),
                                     ("a3", "a3  observed control (copy)")]):
        ax.scatter(v["y"], v[k], s=6, color=CA[k], alpha=0.6, lw=0)
        ax.plot([lo, hi], [lo, hi], color=GRID, ls="--", lw=0.8)
        ax.text(0.04, 0.96, f"r = {corr(v[k], v['y']):.3f}", transform=ax.transAxes, va="top", bbox=BOX)
        ax.set_title(title, fontsize=10); ax.set_xlabel("Observed, stimulated (log1p CPM)")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Predicted (log1p CPM)")
    fig.suptitle(f"a (example)  {LAB[r.dataset]} | {r.cls} | {r.group} | {SETS[which][2]}; one point per gene", fontsize=10)
    fig.tight_layout(); [fig.savefig(f"{R}/figures/panel_a_example_{which}.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)


def fig_b_examples(t, store, which, sym):
    """x = predicted LFC, y = observed LFC; the observed-LFC distribution is the marginal on the right."""
    s = t[t.gene_set == which].dropna(subset=["r_replicate"])
    ex = s.sort_values("r_replicate", ascending=False).groupby("dataset").head(1).set_index("dataset").reindex(DS).dropna(subset=["pseudobulk"])
    n = len(ex)
    fig = plt.figure(figsize=(4.9 * n, 5.0))
    outer = fig.add_gridspec(1, n, wspace=0.28)
    for j, (d, r) in enumerate(ex.iterrows()):
        v = store[(d, r.pseudobulk)]; obs, prd = v["obs"], v["prd"]
        g = outer[0, j].subgridspec(2, 2, width_ratios=[6, 1], height_ratios=[1, 6], wspace=0.04, hspace=0.04)
        ax = fig.add_subplot(g[1, 0]); axt = fig.add_subplot(g[0, 0], sharex=ax); axr = fig.add_subplot(g[1, 1], sharey=ax)
        lim = max(np.abs(obs).max(), np.abs(prd).max()) * 1.05
        bins = np.linspace(-lim, lim, 61)
        axt.hist(prd, bins=bins, color="#9B9A97")                              # predicted LFC (x marginal)
        axr.hist(obs, bins=bins, color="#9B9A97", orientation="horizontal")   # observed LFC (y marginal)
        for a_ in (axt, axr):
            for sp in ("top", "right", "left", "bottom"): a_.spines[sp].set_visible(False)
            a_.tick_params(axis="both", which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
        ax.scatter(prd, obs, s=6, color=COLD[d], alpha=0.6, lw=0)
        ax.plot([-lim, lim], [-lim, lim], color=GRID, ls="--", lw=0.8)
        ax.axhline(0, color=GRID, lw=0.5, ls=":"); ax.axvline(0, color=GRID, lw=0.5, ls=":")
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        de = "n/a" if np.isnan(r.r_lfc_de) else f"{r.r_lfc_de:.2f}"
        ax.text(0.03, 0.97, f"all genes r = {r.r_lfc_all:.2f} (replicate {r.r_replicate:.2f})\n"
                            f"expressed (>={EXPR:.0f} CPM) r = {r.r_lfc_expr:.2f} (replicate {r.r_replicate_expr:.2f}; n={int(r.n_expr)})\n"
                            f"|LFC|>1 elsewhere r = {de} (n={int(r.n_de)})",
                transform=ax.transAxes, va="top", fontsize=7.5, bbox=BOX)
        axt.set_title(f"{LAB[d]} | {r.cls} | {r.group}", fontsize=9.5)
        ax.set_xlabel("Predicted LFC (log2)")
        if j == 0: ax.set_ylabel("Observed LFC (log2)")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.suptitle(f"b  Each point is one gene, within one held-out pseudobulk | {SETS[which][2]}", y=1.02, fontsize=10)
    [fig.savefig(f"{R}/figures/panel_b_examples_{which}.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)


def fig_b_units(us, which):
    u = us[(us.gene_set == which)].dropna(subset=["ceiling_expr"])
    fig, ax = plt.subplots(figsize=(5.8, 5.6))
    ax.plot([0, 1], [0, 1], color=GRID, ls="--", lw=0.8)
    for d in DS:
        x = u[u.dataset == d]
        ax.scatter(np.sqrt(x.ceiling_expr.clip(lower=0)), x.r_unit_expr, s=22, color=COLD[d], alpha=0.85, lw=0, label=f"{LAB[d]} ({len(x)} units)")
    ax.set_xlim(0, 1); ax.set_ylim(min(-0.1, u.r_unit_expr.min() - 0.05), 1)
    ax.axhline(0, color=GRID, lw=0.5, ls=":")
    ax.set_xlabel("Best achievable r (sqrt of split-half ceiling)"); ax.set_ylabel("Bolero r, pooled unit LFC")
    ax.set_title(f"b (unit level)  each point: one dataset x cell class x group, expressed genes\n{SETS[which][2]}", fontsize=9.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); [fig.savefig(f"{R}/figures/panel_b_units_{which}.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)


def fig_b_crossfit(cf, which):
    u = cf[cf.gene_set == which]
    fig, ax = plt.subplots(figsize=(5.8, 5.6))
    lo = min(-0.2, u.r_cross_expr.min() - 0.05, u.r_half_expr.min() - 0.05)
    ax.plot([lo, 1], [lo, 1], color=GRID, ls="--", lw=0.8)
    ax.axhline(0, color=GRID, lw=0.5, ls=":"); ax.axvline(0, color=GRID, lw=0.5, ls=":")
    for d in DS:
        x = u[u.dataset == d]
        ax.scatter(x.r_half_expr, x.r_cross_expr, s=24, color=COLD[d], alpha=0.85, lw=0, label=f"{LAB[d]} ({len(x)} units)")
    k = int((u.r_cross_expr > u.r_half_expr).sum())
    ax.text(0.03, 0.97, f"model above replicate: {k}/{len(u)} units\nsign test p = {binomtest(k, len(u)).pvalue:.1e}",
            transform=ax.transAxes, va="top", fontsize=8.5, bbox=BOX)
    ax.set_xlim(lo, 1); ax.set_ylim(lo, 1)
    ax.set_xlabel("Replicate: observed LFC, half 1 vs half 2"); ax.set_ylabel("Bolero LFC from half 1 vs observed half 2")
    ax.set_title(f"b (unit level, cross-fitted)  one point per dataset x cell class x group\nexpressed genes | {SETS[which][2]}", fontsize=9.5)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); [fig.savefig(f"{R}/figures/panel_b_crossfit_{which}.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)


def fig_b_summary(t):
    sets = [w for w in ("train", "test") if (t.gene_set == w).any()]
    fig, axs = plt.subplots(1, len(sets), figsize=(8.5 * len(sets), 4), sharey=True, squeeze=False)
    for ax, which in zip(axs[0], sets):
        s0 = t[t.gene_set == which]
        for j, d in enumerate(DS):
            s = s0[s0.dataset == d]
            for k, (col, grey) in enumerate([("r_lfc_all", False), ("r_lfc_expr", False), ("r_replicate_expr", True)]):
                v = s[col].dropna().values; x = j * 4 + k
                ax.scatter(x + np.random.default_rng(0).uniform(-0.25, 0.25, len(v)), v, s=6,
                           color="#9B9A97" if grey else COLD[d], alpha=0.5 if grey else 0.85, lw=0)
                if len(v): ax.hlines(np.median(v), x - 0.35, x + 0.35, color=TXT, lw=1.2)
        ax.set_xticks([j * 4 + k for j in range(len(DS)) for k in range(3)])
        ax.set_xticklabels([f"{LAB[d]}\n{l}" if k == 1 else l for d in DS for k, l in enumerate(["all", "expr.", "rep."])], fontsize=7.5)
        ax.axhline(0, color=GRID, lw=0.6, ls=":"); ax.set_title(SETS[which][2], fontsize=9.5)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axs[0][0].set_ylabel("Pearson r of LFC, per pseudobulk")
    fig.suptitle("b (all pseudobulks)  model LFC r on all genes / on expressed genes (>=20 CPM); grey = replicate r on expressed genes; line = median", fontsize=10)
    fig.tight_layout(); [fig.savefig(f"{R}/figures/panel_b_summary.{e}", dpi=200, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)


def main():
    os.makedirs(f"{R}/figures", exist_ok=True)
    tabs, stores = [], {}
    for which in ("train", "test"):
        t, store = score_set(which)
        if len(t):
            tabs.append(t); stores[which] = store
    t = pd.concat(tabs); t.to_csv(f"{R}/stim_rna_scores.tsv", sep="\t", index=False, float_format="%.4f")
    st = stats(t); st.to_csv(f"{R}/stim_rna_stats.tsv", sep="\t", index=False, float_format="%.4g")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
    print(st.round(4).to_string(index=False))
    sym = {}
    for d in DS:
        v = ad.read_h5ad(f"{SNAP}/metacell/adata/gene/{d}.meta_cell.gene_count.h5ad", backed="r").var
        if "gene_name" in v.columns:                       # MS has no annotation; all five share mm10 Ensembl ids
            sym.update(dict(zip(v.index.str.split(".").str[0], v.gene_name)))
    us = pd.concat([unit_level(t, store, which) for which, store in stores.items()])
    us.to_csv(f"{R}/stim_rna_units.tsv", sep="\t", index=False, float_format="%.4f")
    agg = us.groupby(["gene_set", "dataset"]).agg(units=("unit", "size"), units_with_ceiling=("ceiling", "count"),
                                                  r_unit=("r_unit", "median"), ceiling=("ceiling", "median"), frac=("frac", "median"),
                                                  r_unit_expr=("r_unit_expr", "median"), ceiling_expr=("ceiling_expr", "median"),
                                                  frac_expr=("frac_expr", "median"))
    print("\nunit level (pooled pseudobulks of each dataset x cell class x group):"); print(agg.round(3).to_string())
    cf = pd.concat([unit_crossfit(t, store, which) for which, store in stores.items()])
    cf.to_csv(f"{R}/stim_rna_units_crossfit.tsv", sep="\t", index=False, float_format="%.4f")
    rows = []
    for (w, d), x in list(cf.groupby(["gene_set", "dataset"])) + [((w, "all"), x) for w, x in cf.groupby("gene_set")]:
        k = int((x.r_cross_expr > x.r_half_expr).sum())
        rows.append(dict(gene_set=w, dataset=d, units=len(x), r_cross=x.r_cross.median(), r_half=x.r_half.median(),
                         r_cross_expr=x.r_cross_expr.median(), r_half_expr=x.r_half_expr.median(),
                         units_model_above_replicate=f"{k}/{len(x)}", p_sign=binomtest(k, len(x)).pvalue if len(x) else np.nan))
    cfs = pd.DataFrame(rows); cfs.to_csv(f"{R}/stim_rna_crossfit_stats.tsv", sep="\t", index=False, float_format="%.4g")
    print("\ncross-fitted unit level (model from half 1 vs observed half 2; replicate = observed half 1 vs half 2):")
    print(cfs.round(3).to_string(index=False))
    for which, store in stores.items():
        fig_a_summary(t, st, which); fig_a_example(t, store, which, sym); fig_b_examples(t, store, which, sym)
        fig_b_units(us, which); fig_b_crossfit(cf, which)
    fig_b_summary(t)


if __name__ == "__main__":
    main()
