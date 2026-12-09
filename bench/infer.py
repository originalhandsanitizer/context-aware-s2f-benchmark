"""Bolero (public BorzoiSignalMultiDS checkpoints) inference on fixed windows, without the
official predictor.

Why not the official predictor: BorzoiSignalPredictorMultiModel rebuilds the condition
module by opening every one of the 42 training datasets (row_names inside the tar-packed
parquet stores, 7 genome FASTAs). Here the condition-module shape is read off the
checkpoint itself, so nothing outside this dataset is touched.

What is reproduced from training (bolero 0.0.36):
  cell input   concat(p0 embedding, p1 embedding), 30 + 30 = 60   (EnsemblePairedPseudobulker)
               p0 = mean embedding of the background metacells, p1 = record["embedding"]
  cond input   {term: value}; continuous terms as-is, categorical terms one-hot (PredefinedCondEncoder)
  shared input {"__genome__": one-hot over the sorted 7 training genomes}
  signal       log1p(background 32-bp bin sums, normalised to 5M fragments)
               reference.bw stores exactly that value on 32-bp spans, so ONE value per bin.
               mode "x32" reproduces the official predictor, whose _RefBigwig.fetch sums the
               32 per-base values of each span (32x the training scale).
  output       16352 bins x 32 bp = 523,264 bp, i.e. the 524,288-bp input minus 512 bp per side
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, torch, joblib, pysam, pyBigWig

BW = "__BENCH_ROOT__"
os.chdir(BW)                       # configs reference wmb/... relative to here
sys.path.insert(0, f"{BW}/bench")
GENOMES = sorted(["calJac4", "hg38", "mCalJac1.pat.X", "mm10", "monDom5.split", "panPan3", "rheMac10"])
L, NB, CROP_BINS = 524288, 16384, 16


def cond_kwargs_from_state_dict(sd):
    order, spec = [], {}
    for k, v in sd.items():
        p = k.split(".")
        if p[0] != "cond_emb_module":
            continue
        if p[1] == "cell_encoder_dict" and p[3:6] == ["layers", "0", "weight"]:
            order.append(p[2]); spec.setdefault(p[2], {})["cell"] = int(v.shape[1])
        elif p[1] == "cond_encoder_dict" and p[4:7] == ["layers", "0", "weight"]:
            spec.setdefault(p[2], {})[p[3]] = int(v.shape[1])
    shared = {}
    for k, v in sd.items():
        p = k.split(".")
        if p[:2] == ["cond_emb_module", "shared_encoder"] and p[3:6] == ["layers", "0", "weight"]:
            shared[p[2]] = int(v.shape[1])
    return {"dataset_order": order, "dataset_specific_dims": {d: spec[d] for d in order},
            "dataset_shared_dims": shared}


def build_model(model_dir, device):
    from bolero.tl.model.borzoi.model_lora import BorzoiLoRAMulti
    cfg = json.load(open(f"{model_dir}/config.json"))
    sd = torch.load(f"{model_dir}/checkpoint.pt", map_location="cpu", weights_only=False)["state_dict"]
    ck = cond_kwargs_from_state_dict(sd)
    cfg["cond_module_kwargs"] = {**(cfg.get("cond_module_kwargs") or {}), **ck}
    default = BorzoiLoRAMulti.get_default_config()
    mc = {**default, **{k: v for k, v in cfg.items() if k in default}}
    model = BorzoiLoRAMulti.create_from_config(mc)
    model.convert_to_lora()
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), ck


class Fasta:
    LUT = np.zeros((256, 4), dtype=np.uint8)
    for i, b in enumerate("ACGT"):
        LUT[ord(b), i] = 1

    def __init__(self, path):
        self.fa = pysam.FastaFile(path)

    def onehot(self, chrom, start, end):
        s = self.fa.fetch(chrom, start, end).upper()
        assert len(s) == end - start, (chrom, start, end, len(s))
        return self.LUT[np.frombuffer(s.encode(), dtype=np.uint8)].T.copy()   # (4, L)


def ref_bins(bw, chrom, start, end):
    v = np.nan_to_num(bw.values(chrom, start, end, numpy=True)).reshape(-1, 32)
    return v.mean(1)      # windows are 32-aligned, so each row is one constant span


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dataset-key", required=True)
    ap.add_argument("--genome", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--ref-bw", required=True)
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--peaks", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--modes", default="bin,none")
    ap.add_argument("--tile-ids", default="all", help="all | a:b | comma list")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda")
    t0 = time.time()
    model, ck = build_model(a.model_dir, dev)
    assert a.dataset_key in ck["dataset_order"], a.dataset_key
    di = ck["dataset_order"].index(a.dataset_key)
    cem = model.cond_emb_module
    print(f"model loaded in {time.time()-t0:.0f}s; dataset {a.dataset_key} idx {di}; "
          f"dims {ck['dataset_specific_dims'][a.dataset_key]}", flush=True)

    tiles = pd.read_csv(a.tiles, sep="\t")
    peaks = pd.read_csv(a.peaks, sep="\t")
    if a.tile_ids != "all":
        if ":" in a.tile_ids:
            s, e = map(int, a.tile_ids.split(":")); ids = list(range(s, min(e, len(tiles))))
        else:
            ids = [int(x) for x in a.tile_ids.split(",")]
    else:
        ids = list(range(len(tiles)))
    ids = [i for i in ids if (peaks.tile == i).any()]
    st = joblib.load(a.states)
    names, cell = st["names"], torch.tensor(st["cell"], dtype=torch.float32)
    cond = None if st.get("cond") is None else {k: torch.tensor(v, dtype=torch.float32) for k, v in st["cond"].items()}
    g = torch.zeros(1, len(GENOMES)); g[0, GENOMES.index(a.genome)] = 1
    with torch.no_grad():
        emb = cem.forward_single_dataset(
            cell_emb=cell.to(dev),
            cond_emb=None if cond is None else {k: v.to(dev) for k, v in cond.items()},
            shared_emb={"__genome__": g.repeat(len(names), 1).to(dev)},
            dataset_key=di).float()
    print("condition embedding", tuple(emb.shape), flush=True)

    modes = a.modes.split(",")
    fa, bw = Fasta(a.fasta), pyBigWig.open(a.ref_bw)
    sel = peaks[peaks.tile.isin(ids)].reset_index(drop=True)
    nS, nP = len(names), len(sel)
    out = {m: np.zeros((nS, nP), np.float32) for m in modes}
    prof = {m: np.zeros((nS, nP, 32), np.float16) for m in modes}
    base = np.zeros(nP, np.float32)                   # copy-the-background baseline
    base_prof = np.zeros((nP, 32), np.float16)
    ntot = 0; tstart = time.time()
    for n_t, ti in enumerate(ids):
        r = tiles.iloc[ti]
        chrom, ws = r.Chromosome, int(r.Start)
        x = torch.from_numpy(fa.onehot(chrom, ws, ws + L)).float().to(dev)
        sig_bins = ref_bins(bw, chrom, ws, ws + L)
        pk = sel[sel.tile == ti]
        rows = pk.index.values
        os_ = ws + CROP_BINS * 32
        # fractional overlap of each peak with each output bin
        W = []
        for s, e in zip(pk.Start.values, pk.End.values):
            b0, b1 = (s - os_) // 32, (e - 1 - os_) // 32
            bins = np.arange(b0, b1 + 1)
            lo = np.maximum(os_ + bins * 32, s); hi = np.minimum(os_ + bins * 32 + 32, e)
            W.append((bins, (hi - lo) / 1.0))
        cbin = ((pk.Start.values + pk.End.values) // 2 - os_) // 32
        pb = np.clip(cbin[:, None] + np.arange(-16, 16)[None, :], 0, NB - 2 * CROP_BINS - 1)
        # baseline: the reference track itself, per-32bp value, cropped like the output
        ref_out = sig_bins[CROP_BINS:NB - CROP_BINS]
        base[rows] = [np.sum(ref_out[b] * w / 32) for b, w in W]
        base_prof[rows] = ref_out[pb]
        for m in modes:
            if m == "none":
                sig = None
            else:
                s_ = sig_bins * (32.0 if m == "x32" else 1.0)
                sig = torch.log1p(torch.from_numpy(s_).float()).to(dev)[None, None, :]
            for i in range(0, nS, a.bs):
                e_ = emb[i:i + a.bs]; b = e_.shape[0]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    y = model(x[None].expand(b, -1, -1), embedding=e_,
                              signal=None if sig is None else sig.expand(b, -1, -1), crop=True)
                y = y.float()[:, 0].cpu().numpy()          # (b, 16352)
                ntot += b
                out[m][i:i + b, rows] = np.stack([[np.sum(yy[bb] * ww / 32) for bb, ww in W] for yy in y])
                prof[m][i:i + b, rows] = y[:, pb]
        el = time.time() - tstart
        print(f"tile {n_t+1}/{len(ids)} ({chrom}:{ws}) peaks {len(pk)} | {ntot} fwd, "
              f"{el/ntot*1000:.0f} ms/fwd, eta {el/(n_t+1)*(len(ids)-n_t-1)/60:.0f} min", flush=True)
    np.savez_compressed(a.out, names=np.array(names), peak_id=sel.pid.values, tile=sel.tile.values,
                        base=base, base_prof=base_prof,
                        **{f"pred_{m}": out[m] for m in modes}, **{f"prof_{m}": prof[m] for m in modes})
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
