#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# GPU job, one gfx1151 runner: stock r14.2 (base) vs r14.2 + port of ggml-org#35314 (head), NemoChonk-Nano UD-Q4_K_XL (the
# GGUF Studio loads). llama-bench pp512/pp2048 (+tg64) in 3 alternating rounds, engagement (headtrace launch counter) and
# kill switch, greedy text both arms, test-backend-ops MUL_MAT both arms + small-K perf cases.
set +e
W="$AMD_CI_WORK"; O="$W/out"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128; mkdir -p "$O" "$RR" "$W/bins"
log() { echo "[$(date +%T)] $*" | tee -a "$O/job.log"; }
tar xzf "$W/art/nc_bins.tar.gz" -C "$W/bins" || { log "no binaries"; exit 2; }
curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1
export LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib"
log "start; $(free -g | sed -n 2p); $(df -h "$W" | tail -1)"
# test-backend-ops first (no model needed): full MUL_MAT both arms, small-K subset with the trace counter, perf cases
SK=',k=[1-8],bs=\[1,1\],nr=\[1,1\]'
for arm in head base; do
  timeout 3000 "$W/bins/$arm/test-backend-ops" test -o MUL_MAT -b ROCm0 > "$O/tbo_mulmat_$arm.log" 2>&1
  log "tbo MUL_MAT $arm rc=$? $(grep -E 'tests passed' "$O/tbo_mulmat_$arm.log" | tail -1) fails=$(grep -c FAIL "$O/tbo_mulmat_$arm.log")"
done
grep FAIL "$O/tbo_mulmat_head.log" | sed 's/\x1b\[[0-9;]*m//g' | sort > "$O/tbo_fail_head.txt"; grep FAIL "$O/tbo_mulmat_base.log" | sed 's/\x1b\[[0-9;]*m//g' | sort > "$O/tbo_fail_base.txt"
GGML_CUDA_MM_SMALL_K_TRACE=1 timeout 900 "$W/bins/headtrace/test-backend-ops" test -o MUL_MAT -b ROCm0 -p "$SK" > "$O/tbo_smallk_headtrace.log" 2>&1
log "tbo small-K subset headtrace rc=$? $(grep -E 'tests passed' "$O/tbo_smallk_headtrace.log" | tail -1) $(grep -m1 'MM_SMALL_K_TRACE total' "$O/tbo_smallk_headtrace.log")"
for arm in base head; do
  timeout 900 "$W/bins/$arm/test-backend-ops" perf -o MUL_MAT -b ROCm0 -p 'n=(3072|1572864),k=[13],bs=\[1,1\]' > "$O/tbo_perf_$arm.log" 2>&1
  log "tbo perf $arm rc=$?"; grep -E 'MUL_MAT' "$O/tbo_perf_$arm.log" | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$O/job.log"
done
# model: Studio's NemoChonk GGUF, pinned revision, sha256 = LFS oid
M="$W/models_nc"; mkdir -p "$M"; REV=230bd63684ec5070de38c6feecec8ce2767de429; B="https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/$REV/UD-Q4_K_XL"
F1="$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"; F2="$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf"
curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$F1" "$B/$(basename "$F1")" & p1=$!
curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$F2" "$B/$(basename "$F2")" & p2=$!
wait $p1; wait $p2
printf '%s  %s\n%s  %s\n' acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d "$F1" c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4 "$F2" | sha256sum -c - | tee -a "$O/job.log" || { log "model sha mismatch"; exit 2; }
log "model ok; $(free -g | sed -n 2p)"
UMA=()
"$W/bins/base/llama-bench" -m "$F1" -ngl 99 -fa 1 -p 64 -n 0 -r 1 -o jsonl > "$O/smoke.jsonl" 2> "$O/smoke.err"
if [ ! -s "$O/smoke.jsonl" ]; then
  log "smoke failed without UMA (tail: $(tail -3 "$O/smoke.err" | tr '\n' ' ')); retry GGML_CUDA_ENABLE_UNIFIED_MEMORY=1"; UMA=(GGML_CUDA_ENABLE_UNIFIED_MEMORY=1)
  env "${UMA[@]}" "$W/bins/base/llama-bench" -m "$F1" -ngl 99 -fa 1 -p 64 -n 0 -r 1 -o jsonl > "$O/smoke.jsonl" 2> "$O/smoke_uma.err"
fi
log "smoke rc=$? env=${UMA[*]} $(head -c 300 "$O/smoke.jsonl")"
grep -a -E 'load_tensors|ROCm0 model buffer|ggml_cuda_init|Device 0' "$O/smoke.err" "$O/smoke_uma.err" 2>/dev/null | head -12 >> "$O/job.log"
BENCH() { local arm=$1 tag=$2; shift 2; local envs=(${UMA[@]+"${UMA[@]}"}); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env ${envs[@]+"${envs[@]}"} timeout 1800 "$W/bins/$arm/llama-bench" "$@" -o jsonl > "$O/bench_$tag.jsonl" 2> "$O/bench_$tag.err"
  log "bench $tag rc=$? $(python3 -c "import json
for l in open('$O/bench_$tag.jsonl'):
    d=json.loads(l); print('p%d n%d ub%d %.2f+-%.2f' % (d['n_prompt'],d['n_gen'],d['n_ubatch'],d['avg_ts'],d['stddev_ts']), end='; ')" 2>/dev/null) $(grep -a 'MM_SMALL_K_TRACE total' "$O/bench_$tag.err")"; }
PP="-m $F1 -ngl 99 -fa 1 -p 512,2048 -n 64 -ub 512,1536 -b 2048 -r 3"
for r in 1 2 3; do BENCH base r${r}_base -- $PP; BENCH head r${r}_head -- $PP; done
BENCH headtrace trace_on GGML_CUDA_MM_SMALL_K_TRACE=1 -- -m "$F1" -ngl 99 -fa 1 -p 512 -n 16 -r 1
grep -a 'MM_SMALL_K_TRACE' "$O/bench_trace_on.err" | tee "$O/engagement.txt" | head -40 >> "$O/job.log"
BENCH headtrace kill GGML_CUDA_MM_SMALL_K_DISABLE=1 GGML_CUDA_MM_SMALL_K_TRACE=1 -- $PP
# greedy text: same prompt, temp 0, fixed seed, 64 tokens; head twice (A/A)
PROMPT="Explain in three sentences why the sky is blue, then list the first five prime numbers."
for t in base head head2 headtrace_kill; do
  arm=$t; envk=(); [ "$t" = head2 ] && arm=head; [ "$t" = headtrace_kill ] && { arm=headtrace; envk=(GGML_CUDA_MM_SMALL_K_DISABLE=1); }
  env ${UMA[@]+"${UMA[@]}"} ${envk[@]+"${envk[@]}"} timeout 900 "$W/bins/$arm/llama-completion" -m "$F1" -ngl 99 -fa on -no-cnv --temp 0 --top-k 1 --seed 42 -n 64 -p "$PROMPT" > "$O/text_$t.txt" 2> "$O/text_$t.err" < /dev/null
  log "text $t rc=$? md5 $(md5sum < "$O/text_$t.txt" | cut -c1-12) bytes $(wc -c < "$O/text_$t.txt")"
done
log "=== JOB DONE"
test -s "$O/bench_r1_head.jsonl"
