#!/bin/bash
# Holds points per cluster fixed (N/K about 49 and about 195) so K and cluster size are not mixed up.
# usage: bash run_ratio.sh <path to sift_base.fvecs> <results folder> [runner prefix]
DATA="$1"; OUT="$2"; RUNNER="${3:-}"
mkdir -p "$OUT"
for KN in "64 3125" "256 12500" "1024 50000" "64 12500" "256 50000"; do
  set -- $KN; K=$1; N=$2
  for S in 0 1 2; do
    f="$OUT/n${N}_k${K}_s${S}.json"
    [ -f "$f" ] || $RUNNER python3 mbar_vs_k.py --data "$DATA" --n $N --k $K --seed $S --out "$f"
  done
done
