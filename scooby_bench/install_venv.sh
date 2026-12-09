set -e
export LD_LIBRARY_PATH="/grid/it/easybuild/easybuild5/software/GCCcore/13.3.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=4 CARGO_BUILD_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4
P=__BENCH_ROOT__/scooby_venv/bin/pip
$P install -q --upgrade pip
$P install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
$P install -q "accelerate>=0.24.1" "enformer-pytorch>=0.8.10" "borzoi-pytorch>=0.4.0" "git+https://github.com/lauradmartens/peft.git" \
   "scanpy>=1.10.3" pyarrow intervaltree polars pyBigWig pyranges safetensors huggingface_hub matplotlib
$P install -q --no-deps git+https://github.com/gagneurlab/scooby.git
__BENCH_ROOT__/scooby_venv/bin/python -c "import scooby, torch, peft, borzoi_pytorch, enformer_pytorch; print('ok', torch.__version__)"
