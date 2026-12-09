#!/bin/bash
TF=$1; NG=$2
for g in $(seq 0 $((NG-1))); do
  CUDA_VISIBLE_DEVICES=$g bash __BENCH_ROOT__/scooby_bench/worker2.sh $TF > ${3}_gpu$g.log 2>&1 &
done
wait
