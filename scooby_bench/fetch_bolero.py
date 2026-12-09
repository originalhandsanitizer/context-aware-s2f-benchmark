from huggingface_hub import hf_hub_download, HfApi
C="__BENCH_ROOT__/bolerodata/hf"
api=HfApi()
refs=[f.path for f in api.list_repo_tree("arcinstitute/bolero-data", repo_type="dataset", path_in_repo="reference_bigwig", recursive=True) if "NeurIPSBMMC" in f.path and hasattr(f, "size")]
print(refs, flush=True)
for p in refs + [f"gene_data/NeurIPSBMMC+None.{s}" for s in ["cond_pseudobulk.log1pCPM.feather","cond_pseudobulk.log1pCPM.reference.joblib.gz","top15000_hvg.joblib"]]:
    print(hf_hub_download("arcinstitute/bolero-data", p, repo_type="dataset", revision="bbd1ef1c282007ababf5bace499b1151aea8be87", cache_dir=C), flush=True)
print(hf_hub_download("arcinstitute/bolero-models", "BorzoiSignalMultiDS/Borzoi10M-Gene/checkpoint.pt", revision="47023a28a4fd647cbc4e99004bf76032dc15c9f6", cache_dir=C), flush=True)
