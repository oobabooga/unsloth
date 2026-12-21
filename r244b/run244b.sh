#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Row 244(b) step 0 (zero code): what CPU_REPACK costs MoE prefill on a non-AMX x86 CPU, and what dropping it costs decode.
# CPU_REPACK's MUL_MAT_ID runs one gemv per routed row (repack.cpp forward_mul_mat_id), never gemm, so prompt-width expert
# matmuls lose the tiled path. Arms (Studio CPU-only shape: -ngl 0, no mmap, ub 512, b 2048):
#   R = stock (repack on)   N = --repack 0   R_aa / N_aa = A/A repeats; ABBA order per round, every arm a fresh process.
# Per model x thread count: pp512, pp4096 (prefill), pp4 (MTP verify width proxy), tg64 (decode); then llama-perplexity KLD
# of N and R_aa against R. Summarise with summ244b.py OUT.
# usage: bash run244b.sh BIN_DIR OUT_DIR MODEL.gguf [MODEL.gguf ...]
#   env: T_LIST="16 8" (default: physical cores and half)  ROUNDS=3  PP=512,4096  TEXT=<text file for KLD> NICE="" (prefix)
set -u
BIN=${1:?bin dir}; OUT=${2:?out dir}; shift 2
[ $# -ge 1 ] || { echo "need at least one model"; exit 2; }
mkdir -p "$OUT"
LOG="$OUT/run.log"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
PHYS=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
T_LIST=${T_LIST:-"$PHYS $((PHYS / 2))"}
ROUNDS=${ROUNDS:-3}
PP=${PP:-512,4096}
NICE=${NICE:-}
lscpu > "$OUT/lscpu.txt" 2>&1; free -g > "$OUT/free.txt" 2>&1
log "=== R244B START === bin $BIN threads [$T_LIST] rounds $ROUNDS pp $PP models $*"
# which CPU variant the dynamic loader picked (zen4 = AVX-512 VNNI/BF16 without AMX; sapphirerapids would add AMX)
$NICE "$BIN/llama-bench" -m "$1" -p 8 -n 0 -r 1 -ngl 0 -t 2 > "$OUT/variant.log" 2>&1
log "variant: $(grep -i -m2 -E 'loaded CPU backend|CPU :' "$OUT/variant.log" | tr '\n' ' ')"

for M in "$@"; do
  name=$(basename "$M" .gguf)
  for t in $T_LIST; do
    for r in $(seq 1 "$ROUNDS"); do
      if [ $((r % 2)) -eq 1 ]; then order="R N N_aa R_aa"; else order="N R R_aa N_aa"; fi
      for a in $order; do
        case $a in R*) rp=1 ;; *) rp=0 ;; esac
        f="$OUT/b_${name}_t${t}_${a}_r${r}"
        [ -s "$f.pp.jsonl" ] && [ -s "$f.tg.jsonl" ] && continue
        $NICE "$BIN/llama-bench" -m "$M" -t "$t" --repack $rp -lm none -ngl 0 -b 2048 -ub 512 -p "$PP" -n 0 -r 1 -o jsonl \
          > "$f.pp.jsonl" 2> "$f.pp.err"
        $NICE "$BIN/llama-bench" -m "$M" -t "$t" --repack $rp -lm none -ngl 0 -b 2048 -ub 512 -p 4 -n 64 -r 2 -o jsonl \
          > "$f.tg.jsonl" 2> "$f.tg.err"
        npp=$(grep -c '"avg_ts"' "$f.pp.jsonl"); ntg=$(grep -c '"avg_ts"' "$f.tg.jsonl")
        if [ "$npp" -eq 0 ] || [ "$ntg" -eq 0 ]; then log "FAILED: llama-bench gave no rows ($f): $(grep -m1 -i error "$f.pp.err" "$f.tg.err")"; exit 5; fi
        log "$name t$t r$r $a done ($npp+$ntg rows)"
      done
    done
  done
  # KLD (not timing): N and R_aa against the R base, all threads
  # Gemma-4 instruct scores raw text at PPL ~8e4 on every CPU variant and both arms (r183 triangulation), so its KLD is
  # meaningless; the KLD leg runs on the other models only (KLD_ALL=1 forces it).
  case "$name" in *gemma*) [ "${KLD_ALL:-0}" = 1 ] || { log "$name: KLD skipped (instruct Gemma PPL is degenerate on raw text)"; continue; } ;; esac
  if [ -n "${TEXT:-}" ] && [ -f "${TEXT:-}" ] && [ ! -s "$OUT/kld_${name}_N.log" ]; then
    t=$(echo "$T_LIST" | awk '{print $1}')
    P=("$BIN/llama-perplexity" -m "$M" -f "$TEXT" -c 2048 --chunks 4 -b 2048 -ub 512 -ngl 0 --load-mode none -t "$t")
    $NICE "${P[@]}" --kl-divergence-base "$OUT/kld_${name}.base" > "$OUT/kld_${name}_R.log" 2>&1
    $NICE "${P[@]}" --no-repack --kl-divergence-base "$OUT/kld_${name}.base" --kl-divergence > "$OUT/kld_${name}_N.log" 2>&1
    $NICE "${P[@]}" --kl-divergence-base "$OUT/kld_${name}.base" --kl-divergence > "$OUT/kld_${name}_R_aa.log" 2>&1
    rm -f "$OUT/kld_${name}.base"
    log "$name KLD N: $(grep -E 'Mean +KLD' "$OUT/kld_${name}_N.log" | tail -1) | R_aa: $(grep -E 'Mean +KLD' "$OUT/kld_${name}_R_aa.log" | tail -1)"
  fi
done
python3 -I "$(dirname "$0")/summ244b.py" "$OUT" | tee "$OUT/summary.txt"
log "=== R244B DONE ==="
