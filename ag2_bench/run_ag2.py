"""Step 2 (needs the API key): AlphaGenome 2 predictions for the fold-3 benchmark, one 1 Mb window x one cell type per call.

  --arm ref    reference conditioning: the bone-marrow condition of each cell type (celltype_map.tsv)
  --arm cells  expression conditioning: up to 256 cells of the cell type (cells/<celltype>.h5ad from make_cells.py)
  --model FOLD_1 (default; folds 3 and 4 held out, as for Scooby and the retrained Bolero) or ALL_FOLDS (fold 3 seen)

Each call is saved as preds/<arm>-<model>/<celltype>/w<wid>.npz and skipped when the file exists, so the run can be
stopped and restarted at any time. Saved per call (every track the server returns, so the channel is chosen at scoring):
  atac_sum   [n_peaks, n_tracks]  predicted scATAC signal summed over each peak's bases, for the peaks of this window
  gex        [n_genes, n_tracks]  SC_GENE_EXPRESSION (CPM) for every gene the server reports in the window
  gexd       [n_genes, 2]         SC_GENE_EXPRESSION_DENOISED (cells arm only)
Network-bound: run on the dev node with <= 4 workers, e.g.
  nohup venv/bin/python run_ag2.py --arm ref > logs/ref-FOLD_1.log 2>&1 &
Smoke test: venv/bin/python run_ag2.py --arm ref --ct "CD14+ Mono" --limit 2 --verbose
"""
import argparse, os, sys, time, threading, concurrent.futures as cf
import numpy as np, pandas as pd
import ag2_common as C

def gids(gm):
    """gene ids of a response; a window without annotated genes comes back as an empty table with no columns"""
    return np.asarray(gm["gene_id"].values, dtype="U") if "gene_id" in gm.columns else np.array([], dtype="U1")


RETRY = {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL", "ABORTED", "UNKNOWN"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["ref", "cells"], required=True); ap.add_argument("--model", default="FOLD_1", choices=["FOLD_1", "ALL_FOLDS"])
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--ct", nargs="*"); ap.add_argument("--limit", type=int)
    ap.add_argument("--ncells", type=int, default=256); ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    import grpc
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client
    OT = dna_client.OutputType
    W = pd.read_csv(f"{C.R}/windows.tsv", sep="\t")
    PK = pd.read_csv(f"{C.SETS}/peaks.tsv", sep="\t").set_index("pid")
    PA = pd.read_csv(f"{C.R}/peak_assign.tsv", sep="\t"); peaks_of = {w: d.pid.values for w, d in PA.groupby("wid")}
    cts = a.ct or C.CT
    if a.arm == "ref":
        cmap = pd.read_csv(f"{C.R}/celltype_map.tsv", sep="\t").set_index("celltype").condition.to_dict()
        miss = [c for c in cts if cmap.get(c, "MISSING") == "MISSING"]
        if miss: print("no condition for", miss, "- skipped (fix celltype_map.tsv)", flush=True)
        cond = {c: cmap[c] for c in cts if c not in miss}
    else:
        import anndata as ad
        cond = {}
        for c in cts:
            x = ad.read_h5ad(f"{C.R}/cells/{C.slug(c)}.h5ad"); cond[c] = x[: a.ncells].copy()
    model = C.client(a.model); out_root = f"{C.R}/preds/{a.arm}-{a.model}"
    wl = W.head(a.limit) if a.limit else W
    # window-major, windows in a fixed random order: every finished window has all cell types, so a partial run is already
    # a random sample of the peaks and genes and compare_ag2.py gives a preliminary score at any time
    wl = wl.sample(frac=1, random_state=0)
    jobs = [(c, r) for r in wl.itertuples() for c in cond if not os.path.exists(f"{out_root}/{C.slug(c)}/w{r.wid}.npz")]
    for c in cond: os.makedirs(f"{out_root}/{C.slug(c)}", exist_ok=True)
    print(f"{a.arm} {a.model}: {len(cond)} cell types x {len(wl)} windows, {len(jobs)} calls to do", flush=True)
    lock = threading.Lock(); st = dict(done=0, fail=0, t0=time.time())

    def one(job):
        c, r = job; iv = genome.Interval(r.Chromosome, int(r.Start), int(r.End))
        req = ([OT.SC_ATAC] if r.atac else []) + [OT.SC_GENE_EXPRESSION] + ([OT.SC_GENE_EXPRESSION_DENOISED] if a.arm == "cells" else [])
        kw = dict(condition=cond[c]) if a.arm == "ref" else dict(cell_conditioning=cond[c], cell_condition_name=C.slug(c))
        for k in range(8):
            try:
                o = model.predict_interval(iv, requested_outputs=req, **kw); break
            except grpc.RpcError as e:
                code = e.code().name
                if code not in RETRY or k == 7:
                    with lock:
                        st["fail"] += 1; print(f"FAIL {c} w{r.wid} {code}: {str(e.details())[:300]}", flush=True)
                    return
                time.sleep(min(300, 5 * 2 ** k))
        sv = {}
        if r.atac:
            td = o.sc_atac; res = td.resolution; v = np.asarray(td.values, dtype=np.float64)
            cs = np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(v, 0)])
            pid = peaks_of.get(r.wid, np.array([], int)); p = PK.loc[pid]
            s = np.clip((p.Start.values - r.Start) // res, 0, len(v)); e = np.clip(-(-(p.End.values - r.Start) // res), 0, len(v))
            sv.update(pid=pid, atac_sum=(cs[e] - cs[s]).astype(np.float32), atac_meta=td.metadata.to_json(), atac_res=res)
        g = o.sc_gene_expression
        sv.update(gene_id=gids(g.gene_metadata), gex=np.asarray(g.values, np.float32), gex_meta=g.track_metadata.to_json(),
                  gene_meta=g.gene_metadata.to_json())
        if a.arm == "cells":
            d = o.sc_gene_expression_denoised
            sv.update(gened_id=gids(d.gene_metadata), gexd=np.asarray(d.values, np.float32), gexd_meta=d.track_metadata.to_json())
        f = f"{out_root}/{C.slug(c)}/w{r.wid}.npz"; np.savez_compressed(f + ".tmp.npz", **sv); os.replace(f + ".tmp.npz", f)
        with lock:
            st["done"] += 1; n = st["done"]
            if a.verbose and n <= 3:
                print(f"\n{c} w{r.wid} {iv}")
                if r.atac: print("SC_ATAC values", v.shape, "resolution", res); print(td.metadata.to_string())
                print("SC_GENE_EXPRESSION values", g.values.shape); print(g.track_metadata.to_string()); print(g.gene_metadata.head(5).to_string(), flush=True)
            if n % 50 == 0 or n == len(jobs):
                dt = time.time() - st["t0"]
                print(f"{n}/{len(jobs)} done, {st['fail']} failed, {dt / n:.2f} s/call, ETA {(len(jobs) - n) * dt / n / 3600:.2f} h", flush=True)

    def safe(job):                                       # one bad response must not stop the run
        try: one(job)
        except Exception as e:
            with lock:
                st["fail"] += 1; print(f"FAIL {job[0]} w{job[1].wid} {type(e).__name__}: {str(e)[:300]}", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex: list(ex.map(safe, jobs))
    print(f"finished: {st['done']} saved, {st['fail']} failed, {(time.time() - st['t0']) / 3600:.2f} h", flush=True)
    sys.exit(1 if st["fail"] else 0)


if __name__ == "__main__":
    main()
