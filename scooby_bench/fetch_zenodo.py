"""Extract selected members of the scooby Zenodo zips via HTTP range requests (no full download)."""
import fsspec, zipfile, os, gzip, shutil, sys
K, N = int(sys.argv[1]), int(sys.argv[2])
OUT = "__BENCH_ROOT__/scooby_bench/data"
SETS = {
 ("15517072", "training_data.zip"): lambda n: n.startswith("training_data/scooby_training_data/") and (
     "/pseudobulks/" in n or n.split("/")[-1] in {"embedding_no_val_genes_new.pq", "celltype_fixed.pq", "test_gene_sequences.csv",
     "val_gene_sequences.csv", "train_val_test_gene_sequences.csv", "sequences.bed", "test_peaks.csv", "atac_peaks.csv",
     "val_peaks.csv", "test_genes.csv", "val_genes.csv", "no_neighbors.npz", "test_gene_hv_sequences.csv"}),
 ("15517764", "reproducibility_data.zip"): lambda n: n.startswith("reproducibility_data/count_eval/") and n.endswith((".pq", ".csv")) or
     n in {"reproducibility_data/gencode.v32.annotation.gtf.gz", "reproducibility_data/transcriptome.pickle",
           "reproducibility_data/neurips-scooby/config.json", "reproducibility_data/neurips-scooby/model.safetensors"},
}
for (rec, name), keep in SETS.items():
    z = zipfile.ZipFile(fsspec.open(f"https://zenodo.org/records/{rec}/files/{name}?download=1", block_size=2**24).open())
    for n_i, i in enumerate(z.infolist()):
        if i.filename.endswith("/") or not keep(i.filename) or n_i % N != K:
            continue
        dst = os.path.join(OUT, i.filename.split("/", 1)[1])
        final = dst[:-3] if dst.endswith(".gz") and not dst.endswith("gtf.gz") else dst
        if os.path.exists(final):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with z.open(i) as src, open(dst + ".part", "wb") as o:
            shutil.copyfileobj(src, o, 2**24)
        os.rename(dst + ".part", dst)
        if final != dst:
            with gzip.open(dst) as g, open(final, "wb") as o:
                shutil.copyfileobj(g, o, 2**24)
            os.remove(dst)
        print("ok", final, flush=True)
