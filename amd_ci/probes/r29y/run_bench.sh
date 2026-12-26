#!/usr/bin/env bash
# run_bench.sh BENCH LOG ROUNDS: designs of one 3x3x3 convolution on this Vulkan card, one process per cell (a lost device ends one cell only)
set -u; B=${1:?}; O=${2:?}; N=${3:-1}; : > "$O"
cell() { timeout 120 "$B" "$@" > cell.txt 2>&1; local rc=$?; grep -E '^(device|CELL)' cell.txt >> "$O"; grep -q '^CELL' cell.txt || echo "CELL $* LOST rc $rc $(tail -n 2 cell.txt | tr '\n' ' ' | cut -c1-300)" >> "$O"; }
D=(as2d direct "strips 1024" "concat 1024" "gemm 1024" "amd 1024" taps wino)
for d in "${D[@]}"; do for l in check-64 check-512 check-wan; do cell $l $d; done; done
for r in $(seq 1 $N); do
  [ $((r % 2)) = 1 ] && S=("${D[@]}") || { S=(); for ((i=${#D[@]}-1; i>=0; i--)); do S+=("${D[$i]}"); done; }
  for l in ltx-512 ltx-256 ltx-128 ltx-1024-4096 wan-1024-512 wan-256; do for d in "${S[@]}"; do cell $l $d; done; done
done
for l in ltx-512 ltx-128 wan-256; do for m in 256 512 2048; do cell $l strips $m; done; for m in 60 500 1000 2000; do cell $l as2d $m; done; done
cell ltx-512-clip as2d; cell ltx-512-clip strips 1024; cell ltx-512-clip direct
echo "OK $(grep -c OK "$O")"; grep -vE 'OK$|^device' "$O" || true
