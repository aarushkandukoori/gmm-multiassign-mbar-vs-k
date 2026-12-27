#!/bin/bash
# Runs the K sweep on a 200k SIFT1M subset (3 seeds per K, 2 at K=4096 to save time), then one full-SIFT1M anchor at K=1024.
# usage: bash run_all.sh <path to sift_base.fvecs> <results folder> [runner prefix]
DATA="$1"; OUT="$2"; RUNNER="${3:-}"
mkdir -p "$OUT"
for K in 64 256 1024 4096; do
  SEEDS="0 1 2"; [ $K = 4096 ] && SEEDS="0 1"
  for S in $SEEDS; do
    f="$OUT/n200000_k${K}_s${S}.json"
    [ -f "$f" ] || $RUNNER python3 mbar_vs_k.py --data "$DATA" --n 200000 --k $K --seed $S --out "$f"
  done
done
f="$OUT/n1000000_k1024_s0.json"
[ -f "$f" ] || $RUNNER python3 mbar_vs_k.py --data "$DATA" --n 1000000 --k 1024 --seed 0 --out "$f"
