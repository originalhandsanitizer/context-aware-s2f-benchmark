"""How stimulation moves a cell state, in the representations Bolero uses, vs the control states it was trained on.

Per activity dataset, all clean pseudobulks (mixed ones dropped), control and stimulated:
  input  the pseudobulk's cell-state embedding (30-d, the dataset's own PMultiVI; record['embedding'])
  e      Bolero's conditioning vector for it: '<D>+Control' cell encoder applied to [p0 control background, embedding]
         (512-d; the part of e that differs between pseudobulks)
UMAP of each space (fit on that dataset's pseudobulks), colour = cell class, hollow = control, filled = stimulated;
arrows go from each cell class's control centroid to the centroid of each of its stimulated groups.
Quantification per unit (dataset x class x stimulated group vs its matched control group):
  shift = |mean(stim) - mean(ctrl)| / RMS within-control spread, in the full-dimensional space (not the UMAP)
compared between spaces and against the reproducible RNA response of that unit (stim_ceiling: metacell split-half
LFC ceiling on expressed genes).
"""
import os, sys, re, joblib, numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import umap
B = "__BENCH_ROOT__"
sys.path.insert(0, f"{B}/bench")
from infer import build_model
SNAP = f"{B}/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87"
MD = f"{B}/bolerodata/hf/models--arcinstitute--bolero-models/snapshots/47023a28a4fd647cbc4e99004bf76032dc15c9f6/BorzoiSignalMultiDS/Borzoi10M"
OUT = f"{B}/state_viz"
DS = ["EE", "Stress", "Fear", "MultipleSclerosis", "KA"]          # by stimulus severity, mildest first
LAB = {"KA": "KA", "EE": "EE", "Fear": "Fear", "Stress": "Stress", "MultipleSclerosis": "MS"}
CTRL = {"KA": ["PBS"], "EE": ["Ctrl"], "Fear": ["10d_Neg", "24hr_Neg", "48hr_Neg"],
        "Stress": ["Handling+0", "Handling+15", "Handling+45", "Handling+180"], "MultipleSclerosis": ["Ctrl"]}
PAL = ["#5E87C9", "#E0A44C", "#3FC8B2", "#E8878C", "#A58BD6", "#C77D48", "#9B9A97", "#94A5B8", "#D9B44A", "#6FB28C",
       "#D88FB8", "#7FA7D9", "#B5835A", "#8FD3C6", "#C9A0DC", "#E3B8A0", "#A6B1BD", "#7E9C6B", "#E0C46C", "#B07AA1"]
TXT, GRID = "#D4D4D4", "#77828F"
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT,
                     "axes.edgecolor": GRID, "font.size": 9, "savefig.transparent": True})


def matched(d, g):
    if d == "Fear": return [g.replace("_Trap", "_Neg")]
    if d == "Stress": return [g.replace("Restraint", "Handling")]
    return CTRL[d]


def main():
    torch.set_num_threads(4)
    model, ck = build_model(MD, torch.device("cpu"))
    cem = model.cond_emb_module
    data, rows, pb_rows = {}, [], []
    for d in DS:
        f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
        a = f["pseudobulk_annot"]; cc, gc = a.columns[0], a.columns[1]
        mixed = set(open(f"{B}/bench/{d}_mixed_pb.txt").read().split()); a = a[~a.index.isin(mixed)]
        fc = joblib.load(f"{SNAP}/pseudobulk/condition/control_only/{d}.pseudobulk_records_and_cond.cov5000000.joblib")
        wl = sorted(fc["ensemble_whitelist"])
        p0 = fc["meta_cell_emb"].loc[list(np.random.default_rng(42).choice(wl, min(1000, len(wl)), replace=False))].values.mean(0)
        X = np.stack([f["pseudobulk_records"][p]["embedding"] for p in a.index]).astype(np.float32)
        with torch.no_grad():
            E = cem.cell_encoder_dict[f"{d}+Control"](torch.tensor(np.concatenate([np.repeat(p0[None], len(X), 0), X], 1))).numpy()
        info = pd.DataFrame({"cls": a[cc].values, "group": a[gc].values, "ctrl": a[gc].isin(CTRL[d]).values}, index=a.index)
        U = {k: umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(Z) for k, Z in (("input", X), ("e", E))}
        data[d] = (info, X, E, U)
        for (k, g), s in info[~info.ctrl].groupby(["cls", "group"]):
            c = info.ctrl & (info.cls == k) & info.group.isin(matched(d, g))
            if c.sum() < 3 or len(s) < 3: continue
            r = dict(dataset=d, cls=k, group=g, n_stim=len(s), n_ctrl=int(c.sum()))
            for nm, Z in (("input", X), ("e", E)):
                zs, zc = Z[info.index.get_indexer(s.index)], Z[c.values]
                spread = np.sqrt(((zc - zc.mean(0)) ** 2).sum(1).mean())
                r[f"shift_{nm}"] = np.linalg.norm(zs.mean(0) - zc.mean(0)) / spread
                # per pseudobulk: its own distance to the control centroid; single-pseudobulk noise floor = median
                # leave-one-out distance of each control pseudobulk to the centroid of the other controls
                loo = np.median([np.linalg.norm(zc[i] - np.delete(zc, i, 0).mean(0)) for i in range(len(zc))])
                dist = np.linalg.norm(zs - zc.mean(0), axis=1)
                if nm == "input": pb_rows += [dict(dataset=d, cls=k, group=g, pseudobulk=pb) for pb in s.index]
                for j in range(len(s)):
                    pb_rows[len(pb_rows) - len(s) + j].update({f"shift_{nm}": dist[j] / spread, f"{nm}_over_floor": dist[j] / loo})
            rows.append(r)
        print(d, len(info), "pseudobulks", flush=True)
    q = pd.DataFrame(rows)
    ce = pd.read_csv(f"{B}/stim_ceiling/ceilings_units.tsv", sep="\t")
    ce = ce[ce.modality == "RNA"][["dataset", "cls", "group", "mc_ceil_lfc_expr", "model_lfc_expr"]]
    q = q.merge(ce, on=["dataset", "cls", "group"], how="left")
    q.to_csv(f"{OUT}/state_shift_units.tsv", sep="\t", index=False, float_format="%.4f")
    pq = pd.DataFrame(pb_rows)
    # per-pseudobulk Bolero LFC r on the unit's highly expressed genes (stim_de: >= 20 UMIs per pseudobulk);
    # only the 779 metacell-disjoint held-out pseudobulks have predictions
    sys.path.insert(0, f"{B}/stim_de")
    from fig_a_merged import hicov_masks
    from de_figs import load_module, corr
    HC = hicov_masks("RNA", 20); t_, store = load_module(f"{B}/stim_rna/score.py").score_set("train")
    lr = {}
    for _, r_ in t_.iterrows():
        v = store[(r_.dataset, r_.pseudobulk)]
        m = HC[(r_.dataset, r_.cls, r_.group)].reindex(np.asarray(v["genes"]).astype(str)).fillna(False).values.astype(bool)
        if m.sum() >= 5: lr[(r_.dataset, r_.pseudobulk)] = corr(v["prd"][m], v["obs"][m])
    pq["lfc_r_hicov"] = [lr.get((a_, b_), np.nan) for a_, b_ in zip(pq.dataset, pq.pseudobulk)]
    pq.to_csv(f"{OUT}/state_shift_pseudobulks.tsv", sep="\t", index=False, float_format="%.4f")
    print(q.groupby("dataset")[["shift_input", "shift_e", "mc_ceil_lfc_expr"]].median().round(3).to_string())

    # ---- figure 1: UMAPs, rows = datasets, columns = input / e
    fig, axs = plt.subplots(len(DS), 2, figsize=(13, 5.6 * len(DS)))
    for i, d in enumerate(DS):
        info, X, E, U = data[d]
        classes = sorted(info.cls.unique()); col = {k: PAL[j % len(PAL)] for j, k in enumerate(classes)}
        for jx, (nm, title) in enumerate((("input", "cell-state embedding (input, 30-d PMultiVI)"), ("e", "Bolero conditioning vector e (cell encoder output)"))):
            ax = axs[i, jx]; P = U[nm]
            for k in classes:
                m = (info.cls == k).values
                ax.scatter(P[m & info.ctrl.values, 0], P[m & info.ctrl.values, 1], s=14, facecolors="none", edgecolors=col[k], lw=0.7, alpha=0.8)
                ax.scatter(P[m & ~info.ctrl.values, 0], P[m & ~info.ctrl.values, 1], s=10, color=col[k], lw=0, alpha=0.85, label=k)
                for g in sorted(info[m & ~info.ctrl.values].group.unique()):
                    ms = m & (info.group == g).values; mc = m & info.ctrl.values & info.group.isin(matched(d, g)).values
                    if ms.sum() and mc.sum():
                        a0, a1 = P[mc].mean(0), P[ms].mean(0)
                        ax.annotate("", xy=a1, xytext=a0, arrowprops=dict(arrowstyle="->", color=TXT, lw=0.9))
            ax.set_title(f"{LAB[d]} | {title}", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            if jx == 1:
                ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=1.5)
    fig.suptitle("Pseudobulk cell states, UMAP per dataset: hollow = control (seen in training), filled = stimulated (held out);\n"
                 "arrows: control centroid -> stimulated centroid of the same cell class", fontsize=11, y=1.0)
    fig.tight_layout(); [fig.savefig(f"{OUT}/state_umap.{e}", dpi=180, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)

    # ---- figure 2: quantification
    COLD = {"KA": "#E8878C", "EE": "#3FC8B2", "Fear": "#E0A44C", "Stress": "#5E87C9", "MultipleSclerosis": "#A58BD6"}
    fig, axs = plt.subplots(1, 4, figsize=(21.5, 4.8))
    # panel 4: shift of e in noise-floor units (state_pca.py) vs Bolero unit-level LFC r on highly expressed genes
    # (stim_de/hicov.py, MOD=RNA: mean stimulated/control raw count >= 20 UMIs per pseudobulk)
    from scipy.stats import spearmanr
    w = pq.dropna(subset=["lfc_r_hicov"])
    for d in DS:
        x = q[q.dataset == d]
        xp = pq[pq.dataset == d]
        axs[0].scatter(xp.shift_input, xp.shift_e, s=7, color=COLD[d], alpha=0.5, lw=0)
        axs[0].scatter([], [], s=22, color=COLD[d], label=LAB[d])
        axs[1].scatter(x.shift_input, x.mc_ceil_lfc_expr, s=22, color=COLD[d])
        axs[2].scatter(x.mc_ceil_lfc_expr, x.model_lfc_expr, s=22, color=COLD[d])
        z = w[w.dataset == d]; axs[3].scatter(z.e_over_floor, z.lfc_r_hicov, s=9, color=COLD[d], alpha=0.6, lw=0)
    lim = max(pq.shift_input.max(), pq.shift_e.max()) * 1.05
    axs[0].plot([0, lim], [0, lim], color=GRID, ls="--", lw=0.8); axs[0].set_xlim(0, lim); axs[0].set_ylim(0, lim)
    axs[0].set_xlabel("shift in input embedding (in control-spread units)"); axs[0].set_ylabel("shift in Bolero's e")
    axs[0].text(0.97, 0.03, f"one point per stimulated pseudobulk\n{len(pq)} pseudobulks", transform=axs[0].transAxes, ha="right", va="bottom", fontsize=8.5)
    axs[0].set_title("Does Bolero's encoder keep the stimulated shift?"); axs[0].legend(frameon=False, fontsize=8)
    axs[1].set_xlabel("shift in input embedding"); axs[1].set_ylabel("reproducible RNA response\n(split-half LFC ceiling, expressed genes)")
    axs[1].set_title("Bigger state shift, more reproducible response?")
    axs[2].plot([-0.5, 1], [-0.5, 1], color=GRID, ls="--", lw=0.8)
    axs[2].set_xlabel("reproducible RNA response (ceiling)"); axs[2].set_ylabel("Bolero LFC r, unit level (expressed genes)")
    axs[2].set_title("How much of it Bolero predicts")
    rho, pv = spearmanr(w.e_over_floor, w.lfc_r_hicov)
    axs[3].axvline(1, color=GRID, ls="--", lw=0.8); axs[3].axhline(0, color=GRID, ls=":", lw=0.6)
    axs[3].set_xlabel("shift of e / control noise floor (single pseudobulk)"); axs[3].set_ylabel("Bolero LFC r, per pseudobulk\n(highly expressed genes, >= 20 UMIs)")
    axs[3].set_title("State shift vs predicted response")
    axs[3].text(0.97, 0.03, f"Spearman rho = {rho:.2f}, p = {pv:.1g}\n{len(w)} held-out pseudobulks", transform=axs[3].transAxes, ha="right", va="bottom", fontsize=8.5)
    for ax in axs:
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.suptitle("a, d: one point per stimulated pseudobulk; b, c: one point per unit (dataset x cell class x stimulated group vs its matched control); "
                 "shift = distance to the control centroid / RMS control spread, full-dimensional\n"
                 "d: noise floor for a single pseudobulk = median leave-one-out distance of the control pseudobulks to their centroid", fontsize=10, y=1.03)
    fig.tight_layout(); [fig.savefig(f"{OUT}/state_shift.{e}", dpi=180, bbox_inches="tight") for e in ("png", "svg")]


if __name__ == "__main__":
    main()
