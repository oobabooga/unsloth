#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Row 259 arms (o1 r187). One patched binary; arms differ only by env / flag, every arm a fresh process:
#   R    = stock CPU_REPACK (env unset: one gemv per routed row)
#   G    = GGML_CPU_REPACK_MMID_GEMM=$G_LEVEL (1: q8_0-activation layouts, bit-exact; 2: + q8_K layouts such as q4_K;
#          gemm for experts with >= 9 routed rows, gemv kept for <= 8)
#   N    = --repack 0 (tiled, no repack: the r183 ceiling, different numerics, KLD 0.0218 on Qwen4)
#   R_aa / G_aa = A/A repeats.  Cyclic order per round (each arm sees every slot), Studio CPU-only shape (-ngl 0, -lm none).
# Per model x thread count: pp512/2048/4096 (ub 512), pp4096 at ub 2048, pp4 / pp8 (verify widths, must be flat), tg64.
# Engagement probe: llama-bench -v, G must print the GGML_CPU_REPACK_MMID_GEMM engaged line and R must not (kill switch).
# Quality: llama-perplexity KLD of G, R_aa, N, and stock batch-shape jitter R_ub256 against the R base (c 2048, 4 chunks);
#          greedy llama-simple 64 tokens on 2 long prompts, R vs G vs R_aa (first divergence reported).
# usage: bash run259.sh BIN_DIR OUT_DIR MODEL.gguf [MODEL.gguf ...]   env: T_LIST ROUNDS PP TEXT NICE
set -u
BIN=${1:?bin dir}; OUT=${2:?out dir}; shift 2
[ $# -ge 1 ] || { echo "need at least one model"; exit 2; }
mkdir -p "$OUT"
LOG="$OUT/run.log"; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
PHYS=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
T_LIST=${T_LIST:-"$PHYS $((PHYS / 2))"}
ROUNDS=${ROUNDS:-3}
PP=${PP:-512,2048,4096}
NICE=${NICE:-}
ARMS=(R G N R_aa G_aa)
G_LEVEL=${G_LEVEL:-2}
lscpu > "$OUT/lscpu.txt" 2>&1; free -g > "$OUT/free.txt" 2>&1
log "=== R259 START === level $G_LEVEL bin $BIN threads [$T_LIST] rounds $ROUNDS pp $PP models $*"

arm_env() { case $1 in G*) echo "GGML_CPU_REPACK_MMID_GEMM=$G_LEVEL";; *) echo "";; esac; }
arm_rp()  { case $1 in N*) echo 0;; *) echo 1;; esac; }

for M in "$@"; do
  name=$(basename "$M" .gguf)
  # engagement probe (kill switch): G prints the line, R does not
  for a in R G; do
    env $(arm_env $a) $NICE "$BIN/llama-bench" -m "$M" -t "$(echo $T_LIST | awk '{print $1}')" --repack 1 -lm none -ngl 0 -b 2048 -ub 512 \
      -p 512 -n 0 -r 1 -v > "$OUT/eng_${name}_$a.log" 2>&1
    log "$name engagement $a: $(grep -c 'GGML_CPU_REPACK_MMID_GEMM engaged' "$OUT/eng_${name}_$a.log") line(s) $(grep -m1 -o 'engaged: [^,]*' "$OUT/eng_${name}_$a.log")"
  done
  for t in $T_LIST; do
    for r in $(seq 1 "$ROUNDS"); do
      order=""; for i in 0 1 2 3 4; do order="$order ${ARMS[$(( (i + 2 * (r - 1)) % 5 ))]}"; done
      for a in $order; do
        f="$OUT/b_${name}_t${t}_${a}_r${r}"
        [ -s "$f.pp.jsonl" ] && [ -s "$f.tg.jsonl" ] && [ -s "$f.ub.jsonl" ] && continue
        E=$(arm_env $a); rp=$(arm_rp $a)
        env $E $NICE "$BIN/llama-bench" -m "$M" -t "$t" --repack $rp -lm none -ngl 0 -b 2048 -ub 512 -p "$PP" -n 0 -r 1 -o jsonl \
          > "$f.pp.jsonl" 2> "$f.pp.err"
        env $E $NICE "$BIN/llama-bench" -m "$M" -t "$t" --repack $rp -lm none -ngl 0 -b 2048 -ub 2048 -p 4096 -n 0 -r 1 -o jsonl \
          > "$f.ub.jsonl" 2> "$f.ub.err"
        env $E $NICE "$BIN/llama-bench" -m "$M" -t "$t" --repack $rp -lm none -ngl 0 -b 2048 -ub 512 -p 4,8 -n 64 -r 2 -o jsonl \
          > "$f.tg.jsonl" 2> "$f.tg.err"
        n1=$(grep -c '"avg_ts"' "$f.pp.jsonl"); n2=$(grep -c '"avg_ts"' "$f.ub.jsonl"); n3=$(grep -c '"avg_ts"' "$f.tg.jsonl")
        if [ "$n1" -eq 0 ] || [ "$n2" -eq 0 ] || [ "$n3" -eq 0 ]; then log "FAILED: llama-bench gave no rows ($f): $(grep -m1 -i error "$f".*.err)"; exit 5; fi
        log "$name t$t r$r $a done ($n1+$n2+$n3 rows)"
      done
    done
  done
  # KLD against the R base (numerics, not timing). Gemma instruct raw-text PPL is degenerate (r183) but arm-vs-arm KLD is still a
  # numerics comparison; the Gemma KLD is reported, the gate reads Qwen4 (or any non-Gemma model) first.
  if [ -n "${TEXT:-}" ] && [ -f "${TEXT:-}" ] && [ ! -s "$OUT/kld_${name}_G.log" ]; then
    t=$(echo "$T_LIST" | awk '{print $1}')
    P=("$BIN/llama-perplexity" -m "$M" -f "$TEXT" -c 2048 --chunks 4 -b 2048 -ngl 0 --load-mode none -t "$t" -lv 4)
    $NICE "${P[@]}" -ub 512 --kl-divergence-base "$OUT/kld_${name}.base" > "$OUT/kld_${name}_R.log" 2>&1
    for a in G R_aa N R_ub256; do
      E=$(arm_env $a); X=""; ub=512
      case $a in N) X="--no-repack";; R_ub256) ub=256;; esac
      env $E $NICE "${P[@]}" -ub $ub $X --kl-divergence-base "$OUT/kld_${name}.base" --kl-divergence > "$OUT/kld_${name}_$a.log" 2>&1
      log "$name KLD $a: $(grep -E 'Mean +KLD' "$OUT/kld_${name}_$a.log" | tail -1 | tr -s ' ') | $(grep -E 'Same top p' "$OUT/kld_${name}_$a.log" | tail -1 | tr -s ' ') | engaged $(grep -c 'GGML_CPU_REPACK_MMID_GEMM engaged' "$OUT/kld_${name}_$a.log")"
    done
    rm -f "$OUT/kld_${name}.base"
    # greedy: two long prompts (prefill >= 9 rows per expert so the route engages), 64 tokens
    for pi in 1 2; do
      PR=$(tail -c +$(( pi * 40000 )) "$TEXT" | head -c 3000 | tr '\n' ' ')
      for a in R G R_aa; do
        env $(arm_env $a) $NICE "$BIN/llama-simple" -m "$M" -n 64 "$PR" > "$OUT/gen_${name}_p${pi}_$a.txt" 2> "$OUT/gen_${name}_p${pi}_$a.err"
      done
      log "$name greedy p$pi: R vs G $(cmp -s "$OUT/gen_${name}_p${pi}_R.txt" "$OUT/gen_${name}_p${pi}_G.txt" && echo identical || echo DIFFER), R vs R_aa $(cmp -s "$OUT/gen_${name}_p${pi}_R.txt" "$OUT/gen_${name}_p${pi}_R_aa.txt" && echo identical || echo DIFFER)"
    done
  fi
done
log "=== R259 DONE ==="
