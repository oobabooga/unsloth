#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# speed on one gfx1151 host, arms in turn: old (one FP16 sum) b8192 b4096 b2048; attention alone (4 rounds), then prompts of Qwen3.5 4B (heads of 256) and Qwen3 4B (heads of 128), 3 rounds, median
set +e; . "$GITHUB_WORKSPACE/at/env.sh"; M="$W/models_at"; mkdir -p "$M"
get() { curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$M/$1.gguf" "https://huggingface.co/unsloth/$2" && echo "$3  $M/$1.gguf" | sha256sum -c - | tee -a "$O/job.log"; }
get q35 Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-UD-Q4_K_XL.gguf b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7 &
get q3 Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q4_K_M.gguf f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a & wait
A="old b8192 b4096 b2048"; turn() { A="$(echo $A | awk '{print $2,$3,$4,$1}')"; }
for k in 0 1 2 3; do for a in $A; do AT_PERFG=1 r $a test-backend-ops perf -b ROCm0 -o FLASH_ATTN_EXT > "$O/perf_${a}_$k.txt" 2>&1 || log "perf $a $k rc=$?"; done; turn; done
python3 "$GITHUB_WORKSPACE/at/summ.py" "$O" | tee "$O/summary.txt"; log "attention alone done"
b() { timeout 1500 bash -c '. "$GITHUB_WORKSPACE/at/env.sh"; r '$2' llama-bench -m "'"$M/$1.gguf"'" -ngl 99 -fa 1 -p '$3' -n 0 -r 1 -o jsonl' > "$O/bench_$1_$2_$4.jsonl" 2> "$O/bench_$1_$2_$4.err" || log "bench $1 $2 $4 rc=$?"; }
for k in 0 1 2; do for a in $A; do b q35 $a 8192,32768,65536,98304 $k; b q3 $a 8192,32768 $k; done; turn; done
for k in 3 4 5; do for a in $A; do b q35 $a 8192,32768 $k; b q3 $a 8192,32768 $k; done; turn; done
for k in 6 7; do for a in $A; do b q3 $a 65536 $k; done; turn; done
python3 "$GITHUB_WORKSPACE/at/summ.py" "$O" | tee "$O/summary.txt"; rm -rf "${M:?}"; log "=== JOB DONE"
