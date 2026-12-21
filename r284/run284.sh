#!/bin/bash
# Row 284 arms. usage: bash run284.sh BIN_DIR OUT_DIR MODEL.gguf ; env ARMS ROUNDS TEXT T
set -u
BIN=${1:?}; OUT=${2:?}; MD=${3:?}; mkdir -p "$OUT"
LOG="$OUT/run.log"; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
PHYS=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
T=${T:-$PHYS}; ROUNDS=${ROUNDS:-3}; read -r -a AR <<< "${ARMS:-R A B R_aa B_aa}"; NA=${#AR[@]}
name=$(basename "$MD" .gguf | sed 's/-00001-of-0000[0-9]$//')
lscpu > "$OUT/lscpu.txt" 2>&1
arm_env() { case $1 in R*) echo "";; A*) echo "GGML_CPU_Q4K_ROUTE4=1";; B*) echo "GGML_CPU_Q4K_ROUTE4=1 GGML_CPU_REPACK_MMID_Q4K_EXACT=1";; C*) echo "GGML_CPU_REPACK_MMID_Q4K_EXACT=1";; esac; }
ENG='GGML_CPU_REPACK_MMID_Q4K_EXACT=1 engaged'
log "=== R284 START $name bin $BIN t $T rounds $ROUNDS arms ${AR[*]}"
for a in R A B ${KLD_EXTRA:-}; do
  env $(arm_env $a) "$BIN/llama-bench" -m "$MD" -t "$T" -ngl 0 -b 2048 -ub 512 -p 512 -n 0 -r 1 -v > "$OUT/eng_${name}_$a.log" 2>&1
  log "$name engagement $a: $(grep -c "$ENG" "$OUT/eng_${name}_$a.log") line(s) $(grep -m1 -o "$ENG.*" "$OUT/eng_${name}_$a.log")"
done
grep -m1 -E 'system_info|CPU :' "$OUT/eng_${name}_R.log" >> "$LOG"
for r in $(seq 1 "$ROUNDS"); do
  for i in $(seq 0 $((NA - 1))); do
    a=${AR[$(( (i + 2 * (r - 1)) % NA ))]}
    f="$OUT/b_${name}_${a}_r${r}.jsonl"; [ -s "$f" ] && continue
    env $(arm_env $a) "$BIN/llama-bench" -m "$MD" -t "$T" -ngl 0 -b 2048 -ub 512 -p 2048,8192 -n 32 -r 1 -o jsonl > "$f" 2> "${f%.jsonl}.err"
    n=$(grep -c '"avg_ts"' "$f"); [ "$n" -ge 3 ] || { log "FAILED: bench rows $n ($f): $(grep -m1 -i error "${f%.jsonl}.err")"; exit 5; }
    log "$name r$r $a: $(python3 -c "import json,sys; print(' '.join('p%d/n%d=%.2f'%(j['n_prompt'],j['n_gen'],j['avg_ts']) for j in map(json.loads,open(sys.argv[1]))))" "$f")"
  done
done
if [ -n "${TEXT:-}" ] && [ -f "$TEXT" ]; then
  for a in R A B ${KLD_EXTRA:-}; do
    env $(arm_env $a) "$BIN/llama-perplexity" -m "$MD" -f "$TEXT" -c 2048 --chunks 2 -b 2048 -ub 512 -ngl 0 -t "$T" \
      --kl-divergence-base "$OUT/kld_${name}_$a.base" > "$OUT/kld_${name}_$a.log" 2>&1
    s=$(sha256sum "$OUT/kld_${name}_$a.base" | cut -c1-64)
    echo "$a $s" >> "$OUT/kld_${name}_sha.txt"
    log "$name kldbase $a sha $s engaged $(grep -c "$ENG" "$OUT/kld_${name}_$a.log") $(grep -m1 -o 'Final estimate.*' "$OUT/kld_${name}_$a.log")"
    rm -f "$OUT/kld_${name}_$a.base"
  done
fi
log "=== R284 DONE $name"
