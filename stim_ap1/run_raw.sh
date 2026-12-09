#!/bin/bash
#SBATCH --partition=cpuq
#SBATCH --qos=cpuq_base
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=__BENCH_ROOT__/stim_ap1/logs/raw_%j.out
source __BENCH_ROOT__/bench/env.sh
RECS=$($PY -c "import json;r=json.load(open('$MODELS/Bolero10M+AP1/config.json'))['dataset_records'];print(' '.join(sorted({k.split('+')[0] if k.endswith('+Control') else k for k in r})))")
TODO=""; for r in $RECS; do [ -e __BENCH_ROOT__/stim_ap1/raw/$r.tsv ] || TODO="$TODO $r"; done
echo "records:$TODO"
$PY __BENCH_ROOT__/stim_ap1/ap1_raw.py $TODO
