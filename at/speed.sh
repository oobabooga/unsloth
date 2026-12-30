#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# speed on one gfx1151 host, arms in turn: base head baseN headN; attention alone (5 rounds), then prompts of Gemma 4 (4 rounds, median)
set +e; . "$GITHUB_WORKSPACE/at/env.sh"; M="$W/models_at"; mkdir -p "$M"
get() { curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$M/$2" "https://huggingface.co/unsloth/$1/$2" && echo "$3  $M/$2" | sha256sum -c - | tee -a "$O/job.log"; }
get gemma-4-E4B-it-GGUF/resolve/bfc15c382204943c3a8fff0c750b94ae2364d7a3 gemma-4-E4B-it-UD-Q4_K_XL.gguf 3cf61de12daa015ee0f7b68e7b7c541405bf220e1e942bad8b47cab827d7df80 &
get gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841 gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c & wait
A="base head baseN headN"
for k in 0 1 2 3 4; do for a in $A; do AT_PERF=1 r $a test-backend-ops perf -b ROCm0 -o FLASH_ATTN_EXT > "$O/perf_${a}_$k.txt" 2>&1 || log "perf $a $k rc=$?"; done; A="$(echo $A | awk '{print $2,$3,$4,$1}')"; done
python3 "$GITHUB_WORKSPACE/at/summ.py" "$O" | tee "$O/summary.txt"; log "attention alone done"
for m in gemma-4-E4B-it-UD-Q4_K_XL gemma-4-26B-A4B-it-UD-Q4_K_XL; do for k in 0 1 2 3; do for a in $A; do
  timeout 1200 bash -c '. "$GITHUB_WORKSPACE/at/env.sh"; r '$a' llama-bench -m "'"$M/$m.gguf"'" -ngl 99 -fa 1 -p 8192,32768 -n 0 -r 1 -o jsonl' > "$O/bench_${m}_${a}_$k.jsonl" 2> "$O/bench_${m}_${a}_$k.err" || log "bench $m $a $k rc=$?"; done
  A="$(echo $A | awk '{print $2,$3,$4,$1}')"; done; done
python3 "$GITHUB_WORKSPACE/at/summ.py" "$O" | tee "$O/summary.txt"; rm -rf "${M:?}"; log "=== SPEED DONE"
