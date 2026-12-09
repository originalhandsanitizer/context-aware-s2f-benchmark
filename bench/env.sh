export LD_LIBRARY_PATH="/grid/it/easybuild/easybuild5/software/GCCcore/13.3.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export BOLERODATA_HOME=__BENCH_ROOT__/bolerodata HF_HOME=__BENCH_ROOT__/hf
export TRITON_CACHE_DIR=/tmp/$USER-triton TORCHINDUCTOR_CACHE_DIR=/tmp/$USER-inductor XDG_CACHE_HOME=/tmp/$USER-xdg MPLCONFIGDIR=/tmp/$USER-mpl
export WANDB_MODE=offline TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
mkdir -p /tmp/$USER-triton /tmp/$USER-inductor /tmp/$USER-xdg /tmp/$USER-mpl
# /tmp nearly full on this node (e.g. bamgpu100): keep the compile caches in /dev/shm instead (cache location only)
if [ "$(df -Pk /tmp 2>/dev/null | awk 'NR==2{print $4}')" -lt 5000000 ] 2>/dev/null; then export TRITON_CACHE_DIR=/dev/shm/$USER-triton TORCHINDUCTOR_CACHE_DIR=/dev/shm/$USER-inductor; mkdir -p /dev/shm/$USER-triton /dev/shm/$USER-inductor; fi
PY=__BENCH_ROOT__/venv/bin/python
SNAP=__BENCH_ROOT__/bolerodata/hf/datasets--arcinstitute--bolero-data/snapshots/bbd1ef1c282007ababf5bace499b1151aea8be87
MODELS=__BENCH_ROOT__/bolerodata/hf/models--arcinstitute--bolero-models/snapshots/47023a28a4fd647cbc4e99004bf76032dc15c9f6/BorzoiSignalMultiDS
