"""How much do cell states move between control groups, and how much more after stimulation?

Same representations as state_viz.py / state_pca.py:
  input  the pseudobulk's 30-d PMultiVI embedding (record['embedding'])
  e      Bolero '<D>+Control' cell encoder output (512-d) for [p0 control background, embedding]

Three kinds of distance, all in the full-dimensional space, each divided by the split-half noise floor of the
control group(s) involved (per cell type: split that control group's pseudobulks in two at random, distance between
the two half-centroids, median over 100 splits):
  type -> type   within the reference control group, distance between two cell types' centroids
  ctrl -> ctrl   same cell type, two different control groups (only Stress: Handling+0/15/45/180; Fear: 24hr/48hr/10d_Neg)
  ctrl -> stim   same cell type, stimulated group vs its matched control group

Outputs
  ctrl_vs_stim_summary.{png,svg}   strip plot of the three distance kinds per dataset, input vs e
  ctrl_vs_stim_pca_{Stress,Fear}.{png,svg}
       per cell type centred on its reference control; hollow = control-group centroids joined in time order,
       filled = stimulated centroids, arrow = matched control -> stimulated; dashed circle = reference-control noise floor
  ctrl_vs_stim_units.tsv           every distance used in the summary
"""
import sys, joblib, numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
B = "__BENCH_ROOT__"
sys.path.insert(0, f"{B}/bench"); sys.path.insert(0, f"{B}/state_viz")
from infer import build_model
from state_viz import SNAP, MD, DS, LAB, CTRL, PAL, TXT, GRID, matched
OUT = f"{B}/state_viz"
COLD = {"KA": "#E8878C", "EE": "#3FC8B2", "Fear": "#E0A44C", "Stress": "#5E87C9", "MultipleSclerosis": "#A58BD6"}
ORDER = {"Stress": ["Handling+0", "Handling+15", "Handling+45", "Handling+180"], "Fear": ["24hr_Neg", "48hr_Neg", "10d_Neg"]}
RANK = {"Early": 0, "Late": 1, "Peak": 2, "24hr_Trap": 0, "48hr_Trap": 1, "10d_Trap": 2, "EE1h": 0, "EE6h": 1}
gkey = lambda g: (RANK.get(g, 99), int(g.split("+")[1]) if "+" in g else 0, g)
MARK = ["o", "s", "^", "D"]
plt.rcParams.update({"text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT, "ytick.color": TXT,
                     "axes.edgecolor": GRID, "font.size": 9, "savefig.transparent": True})


def split_half(Z, rng, n=100):
    if len(Z) < 4: return np.nan
    dd = []
    for _ in range(n):
        p = rng.permutation(len(Z)); h = len(p) // 2
        dd.append(np.linalg.norm(Z[p[:h]].mean(0) - Z[p[h:]].mean(0)))
    return float(np.median(dd))


def load():
    torch.set_num_threads(4)
    model, _ = build_model(MD, torch.device("cpu")); cem = model.cond_emb_module
    data = {}
    for d in DS:
        f = joblib.load(f"{SNAP}/pseudobulk/condition/{d}/pseudobulk_records_and_cond.cov5000000.joblib")
        a = f["pseudobulk_annot"]; cc, gc = a.columns[0], a.columns[1]
        a = a[~a.index.isin(set(open(f"{B}/bench/{d}_mixed_pb.txt").read().split()))]
        fc = joblib.load(f"{SNAP}/pseudobulk/condition/control_only/{d}.pseudobulk_records_and_cond.cov5000000.joblib")
        wl = sorted(fc["ensemble_whitelist"])
        p0 = fc["meta_cell_emb"].loc[list(np.random.default_rng(42).choice(wl, min(1000, len(wl)), replace=False))].values.mean(0)
        X = np.stack([f["pseudobulk_records"][p]["embedding"] for p in a.index]).astype(np.float64)
        with torch.no_grad():
            E = cem.cell_encoder_dict[f"{d}+Control"](torch.tensor(np.concatenate([np.repeat(p0[None], len(X), 0), X], 1),
                                                       dtype=torch.float32)).numpy().astype(np.float64)
        info = pd.DataFrame({"cls": a[cc].values, "group": a[gc].values}, index=a.index)
        info["ctrl"] = info.group.isin(CTRL[d])
        data[d] = (info, {"input": X, "e": E})
        print(d, info.shape, flush=True)
    return data


def distances(data):
    rows = []
    for d, (info, Zs) in data.items():
        cgroups = ORDER.get(d, CTRL[d]); ref = cgroups[0]
        sgroups = sorted(set(info.group[~info.ctrl]), key=gkey)
        classes = sorted(set(info.cls))
        for space, Z in Zs.items():
            rng = np.random.default_rng(0)
            m = lambda k, g: ((info.cls == k) & (info.group == g)).values
            cen = {(k, g): Z[m(k, g)].mean(0) for k in classes for g in cgroups + sgroups if m(k, g).sum() >= 2}
            flo = {(k, g): split_half(Z[m(k, g)], rng) for k in classes for g in cgroups if m(k, g).sum() >= 4}
            # type -> type, within the reference control group
            ok = [k for k in classes if (k, ref) in flo and np.isfinite(flo[(k, ref)])]
            for i, k1 in enumerate(ok):
                for k2 in ok[i + 1:]:
                    dist = np.linalg.norm(cen[(k1, ref)] - cen[(k2, ref)]); fl = np.mean([flo[(k1, ref)], flo[(k2, ref)]])
                    rows.append(dict(dataset=d, space=space, kind="type_type", cls=f"{k1}|{k2}", a=ref, b=ref, dist=dist, floor=fl))
            for k in classes:
                # ctrl -> ctrl, same type, every pair of control groups
                cg = [g for g in cgroups if (k, g) in flo and np.isfinite(flo[(k, g)])]
                for i, g1 in enumerate(cg):
                    for g2 in cg[i + 1:]:
                        dist = np.linalg.norm(cen[(k, g1)] - cen[(k, g2)]); fl = np.mean([flo[(k, g1)], flo[(k, g2)]])
                        rows.append(dict(dataset=d, space=space, kind="ctrl_ctrl", cls=k, a=g1, b=g2, dist=dist, floor=fl))
                # ctrl -> stim, matched control
                for g in sgroups:
                    cg_m = matched(d, g)[0]
                    if (k, g) in cen and (k, cg_m) in flo and np.isfinite(flo[(k, cg_m)]):
                        dist = np.linalg.norm(cen[(k, g)] - cen[(k, cg_m)])
                        rows.append(dict(dataset=d, space=space, kind="ctrl_stim", cls=k, a=cg_m, b=g, dist=dist, floor=flo[(k, cg_m)]))
    t = pd.DataFrame(rows); t["ratio"] = t.dist / t.floor
    return t


def fig_summary(t):
    kinds = [("type_type", "cell type vs cell type\n(both control)", "x"), ("ctrl_ctrl", "control vs control\n(same cell type)", "o"),
             ("ctrl_stim", "control vs stimulated\n(same cell type)", "o")]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, space in zip(axs, ["input", "e"]):
        for i, d in enumerate(DS):
            for j, (kind, _, mk) in enumerate(kinds):
                v = t[(t.space == space) & (t.dataset == d) & (t.kind == kind)].ratio.values
                x0 = i + (j - 1) * 0.27
                if len(v) == 0:
                    ax.text(x0, 0.7, "n/a", ha="center", va="top", fontsize=7, color=GRID, rotation=90); continue
                rng = np.random.default_rng(1); xs = x0 + rng.uniform(-0.07, 0.07, len(v))
                if kind == "type_type":
                    ax.scatter(xs, v, s=12, marker=mk, color=GRID, alpha=0.6, lw=0.8)
                elif kind == "ctrl_ctrl":
                    ax.scatter(xs, v, s=22, marker=mk, facecolors="none", edgecolors=COLD[d], lw=0.9, alpha=0.9)
                else:
                    ax.scatter(xs, v, s=22, marker=mk, color=COLD[d], alpha=0.85, lw=0)
                med = np.median(v)
                ax.plot([x0 - 0.11, x0 + 0.11], [med, med], color=TXT if kind != "type_type" else GRID, lw=1.6, zorder=5)
                ax.text(x0 + 0.13, med, f"{med:.1f}", ha="left", va="center", fontsize=6.5, color=TXT)
        ax.axhline(1, color=GRID, ls="--", lw=1); ax.text(len(DS) - 0.45, 1.04, "noise floor", fontsize=7.5, color=GRID, ha="right", va="bottom")
        ax.set_yscale("log"); ax.set_xticks(range(len(DS))); ax.set_xticklabels([LAB[d] for d in DS])
        for i, d in enumerate(DS): ax.get_xticklabels()[i].set_color(COLD[d]); ax.get_xticklabels()[i].set_fontweight("bold")
        ax.set_title({"input": "input embedding (30-d PMultiVI)", "e": "Bolero e (cell encoder output, 512-d)"}[space], fontsize=10)
        ax.set_ylabel("centroid distance / control split-half noise floor" if space == "input" else "")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, alpha=0.25, lw=0.5, which="both")
    h = [plt.Line2D([], [], marker="x", ls="", color=GRID, markersize=6, label="cell type vs cell type (both control)"),
         plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=TXT, markersize=6, label="control vs control, same cell type (different control group)"),
         plt.Line2D([], [], marker="o", ls="", color=TXT, markersize=6, label="control vs stimulated, same cell type (matched control)"),
         plt.Line2D([], [], ls="-", color=TXT, lw=1.6, label="median")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Where do the states sit? one point per pair of centroids; distance in the full space divided by the split-half noise floor "
                 "of the control group(s) involved\nEE, MS, KA have a single control group, so no control-vs-control pairs exist there",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    [fig.savefig(f"{OUT}/ctrl_vs_stim_summary.{e}", dpi=170, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)


def fig_pca(data, d):
    info, Zs = data[d]
    cgroups = ORDER[d]; ref = cgroups[0]
    sgroups = sorted(set(info.group[~info.ctrl]), key=gkey)
    classes = sorted(set(info.cls))
    m = lambda k, g: ((info.cls == k) & (info.group == g)).values
    use = [k for k in classes if m(k, ref).sum() >= 4 and sum(m(k, g).sum() >= 2 for g in cgroups[1:] + sgroups) >= 2]
    col = {k: PAL[j % len(PAL)] for j, k in enumerate(classes)}
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.8))
    for ax, (space, Z) in zip(axs, Zs.items()):
        # centre every class on its reference-control centroid, PCA through all centred pseudobulks of the usable classes
        cen_all, parts = [], {}
        for k in use:
            mu = Z[m(k, ref)].mean(0)
            sel = np.zeros(len(Z), bool)
            for g in cgroups + sgroups: sel |= m(k, g)
            cen_all.append(Z[sel] - mu); parts[k] = mu
        M = np.concatenate(cen_all); Mc = M - M.mean(0)
        _, S, Vt = np.linalg.svd(Mc, full_matrices=False); var = S ** 2 / (S ** 2).sum()
        stim_mean = np.mean([Z[m(k, g)].mean(0) - parts[k] for k in use for g in sgroups if m(k, g).sum() >= 2], 0)
        for q in range(2):
            if stim_mean @ Vt[q] < 0: Vt[q] = -Vt[q]
        proj = lambda V: V @ Vt[:2].T
        rng = np.random.default_rng(0)
        fl2 = float(np.nanmean([split_half(proj(Z[m(k, ref)] - parts[k]), rng) for k in use]))
        flf = float(np.nanmean([split_half(Z[m(k, ref)] - parts[k], np.random.default_rng(0)) for k in use]))
        ax.add_patch(Circle((0, 0), fl2, fill=True, facecolor="#29313A", alpha=0.35, edgecolor=GRID, ls="--", lw=1))
        ax.axhline(0, color=GRID, lw=0.5); ax.axvline(0, color=GRID, lw=0.5)
        ext, txt = fl2, []
        for k in use:
            C = {g: proj((Z[m(k, g)].mean(0) - parts[k])[None])[0] for g in cgroups + sgroups if m(k, g).sum() >= 2}
            cpath = [C[g] for g in cgroups if g in C]
            if len(cpath) > 1:
                P = np.array(cpath); ax.plot(P[:, 0], P[:, 1], color=col[k], lw=1.0, ls="--", alpha=0.7)
            for gi, g in enumerate(cgroups):
                if g in C: ax.scatter(*C[g], s=48, marker=MARK[gi], facecolors="none", edgecolors=col[k], lw=1.3, zorder=4)
            for g in sgroups:
                if g not in C: continue
                gi = cgroups.index(matched(d, g)[0]); src = C.get(matched(d, g)[0], np.zeros(2))
                ax.annotate("", xy=C[g], xytext=src, arrowprops=dict(arrowstyle="-|>", color=col[k], lw=1.4, alpha=0.9))
                ax.scatter(*C[g], s=48, marker=MARK[gi], color=col[k], lw=0, zorder=5)
            ext = max([ext] + [np.abs(v).max() for v in C.values()])
            # full-space numbers: largest control drift from the reference control, median stimulated shift from matched control
            drift = [np.linalg.norm(Z[m(k, g)].mean(0) - parts[k]) for g in cgroups[1:] if m(k, g).sum() >= 2]
            shift = [np.linalg.norm(Z[m(k, g)].mean(0) - Z[m(k, matched(d, g)[0])].mean(0)) for g in sgroups if m(k, g).sum() >= 2 and m(k, matched(d, g)[0]).sum() >= 2]
            txt.append((k, max(drift) / flf if drift else np.nan, np.median(shift) / flf if shift else np.nan))
        ext *= 1.15
        ax.set_xlim(-ext, ext); ax.set_ylim(-ext, ext); ax.set_aspect("equal")
        ax.set_xlabel(f"PC1 ({var[0]:.0%} of variance)"); ax.set_ylabel(f"PC2 ({var[1]:.0%})")
        ax.set_title({"input": "input embedding (30-d PMultiVI)", "e": "Bolero e (cell encoder output, 512-d)"}[space]
                     + f"\nPC1+PC2 = {var[:2].sum():.0%}; dashed circle = {ref} split-half noise floor", fontsize=9.5)
        ax.text(0.02, 0.98, "max control drift / median stimulated shift\n(both / noise floor, full space)", transform=ax.transAxes,
                fontsize=6.8, color=GRID, va="top")
        for n_, (k, dr, sh) in enumerate(sorted(txt, key=lambda r: -np.nan_to_num(r[2]))):
            fmt = lambda v: "-" if not np.isfinite(v) else f"{v:.1f}"
            ax.text(0.02, 0.92 - n_ * 0.04, f"{k}: {fmt(dr)} / {fmt(sh)}", transform=ax.transAxes, fontsize=7.5, color=col[k], va="top",
                    fontweight="bold" if np.isfinite(sh) and sh > 1 else "normal")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    h1 = [plt.Line2D([], [], marker="o", ls="", color=col[k], markersize=7, label=k) for k in use]
    h2 = [plt.Line2D([], [], marker=MARK[i], ls="", markerfacecolor="none", markeredgecolor=TXT, markersize=7,
                     label=f"{g}  /  {[s for s in sgroups if matched(d, s)[0] == g][0] if any(matched(d, s)[0] == g for s in sgroups) else '-'}")
          for i, g in enumerate(cgroups)]
    h2 += [plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=TXT, markersize=7, label="hollow = control centroid"),
           plt.Line2D([], [], marker="o", ls="", color=TXT, markersize=7, label="filled = stimulated centroid"),
           plt.Line2D([], [], ls="--", color=TXT, lw=1, label="control path, in time order"),
           plt.Line2D([], [], ls="-", color=TXT, lw=1.4, label="arrow: matched control -> stimulated")]
    l1 = fig.legend(handles=h1, loc="center left", bbox_to_anchor=(1.0, 0.68), frameon=False, fontsize=8.5, title="cell type", title_fontsize=9)
    fig.add_artist(l1)
    fig.legend(handles=h2, loc="center left", bbox_to_anchor=(1.0, 0.28), frameon=False, fontsize=8.5, title="marker = time point (control / stimulated)", title_fontsize=9)
    fig.suptitle(f"{LAB[d]}: each cell type centred on its {ref} control centroid; how the control centroids drift across control groups "
                 f"vs how far the stimulated centroids move from their matched control", fontsize=10.5, y=1.0)
    fig.tight_layout()
    [fig.savefig(f"{OUT}/ctrl_vs_stim_pca_{d}.{e}", dpi=170, bbox_inches="tight") for e in ("png", "svg")]
    plt.close(fig)


def main():
    data = load()
    t = distances(data)
    t.to_csv(f"{OUT}/ctrl_vs_stim_units.tsv", sep="\t", index=False, float_format="%.4f")
    s = t.groupby(["space", "dataset", "kind"]).ratio.agg(n="size", median="median", q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75), frac_gt1=lambda x: (x > 1).mean())
    print(s.round(2).to_string(), flush=True)
    fig_summary(t)
    for d in ORDER: fig_pca(data, d)
    print("done", flush=True)


if __name__ == "__main__":
    main()
