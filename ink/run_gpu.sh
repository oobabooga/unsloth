#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# GPU job: base vs head (fix.patch) on this gfx1151 runner: Inkling-2-Mini UD-Q4_K_XL llama-bench pp8192/pp16384 (2 rotated rounds,
# A/A), kill switch LLAMA_INKLING_ROCM_DENSE_NMIN=0, tg64 d0/d16384, test-backend-ops FLASH_ATTN_EXT(_BANDED), KLD on wikitext-2.
set +e
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/ink"; O="$W/out"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128; mkdir -p "$O" "$RR" "$W/bins"
log() { echo "[$(date +%T)] $*" | tee -a "$O/job.log"; }
tar xzf "$W/art/ink_bins.tar.gz" -C "$W/bins" || { log "no binaries"; exit 2; }
curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1
export LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib"
M="$W/models_ink"; mkdir -p "$M"; INK="$M/Inkling-2-Mini-UD-Q4_K_XL.gguf"
SHA=e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3
if [ ! -f "$INK.ok" ]; then
  curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$INK" "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_XL.gguf"
  echo "$SHA  $INK" | sha256sum -c - && touch "$INK.ok" || { log "model sha mismatch"; exit 2; }
fi
log "model ok; $(free -g | sed -n 2p)"
BENCH() { local arm=$1 tag=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env ${envs[@]+"${envs[@]}"} timeout 3600 "$W/bins/$arm/llama-bench" "$@" -o jsonl > "$O/bench_$tag.jsonl" 2> "$O/bench_$tag.err"
  log "bench $tag rc=$? $(python3 -c "import json
for l in open('$O/bench_$tag.jsonl'):
    d=json.loads(l); print('p%d n%d d%d %.1f+-%.1f' % (d['n_prompt'],d['n_gen'],d.get('n_depth',0),d['avg_ts'],d['stddev_ts']), end='; ')" 2>/dev/null)"; }
for op in FLASH_ATTN_EXT FLASH_ATTN_EXT_BANDED; do
  timeout 2400 "$W/bins/head/test-backend-ops" -o $op -b ROCm0 > "$O/tbo_$op.log" 2>&1
  log "tbo $op rc=$? $(grep -E 'tests passed|FAIL' "$O/tbo_$op.log" | tail -2 | tr '\n' ' ')"
done
PP="-m $INK -ngl 99 -fa 1 -p 8192,16384 -n 0 -r 2"; TG="-m $INK -ngl 99 -fa 1 -p 0 -n 64 -d 0,16384 -r 2"
BENCH base ink_pp_base_r1 -- $PP; BENCH head ink_pp_head_r1 -- $PP; BENCH head ink_pp_head_r2 -- $PP; BENCH base ink_pp_base_r2 -- $PP
BENCH head ink_pp_head_kill LLAMA_INKLING_ROCM_DENSE_NMIN=0 -- $PP
BENCH base ink_tg_base_r1 -- $TG; BENCH head ink_tg_head_r1 -- $TG; BENCH head ink_tg_head_r2 -- $TG; BENCH base ink_tg_base_r2 -- $TG
PPL() { local arm=$1; shift; timeout 3600 "$W/bins/$arm/llama-perplexity" -m "$INK" -ngl 99 -fa on -c 2048 -b 2048 --chunks 10 -f "$J/wiki.test.raw" "$@"; }
PPL base -ub 512 --kl-divergence-base "$W/base.kld" > "$O/kld_ref_base.log" 2>&1; log "kld ref rc=$?"
PPL base -ub 256 --kl-divergence-base "$W/base.kld" --kl-divergence > "$O/kld_base_ub256.log" 2>&1; log "kld base_ub256 rc=$?"
PPL head -ub 512 --kl-divergence-base "$W/base.kld" --kl-divergence > "$O/kld_head.log" 2>&1; log "kld head rc=$?"
LLAMA_INKLING_ROCM_DENSE_NMIN=0 PPL head -ub 512 --kl-divergence-base "$W/base.kld" --kl-divergence > "$O/kld_head_kill.log" 2>&1; log "kld head_kill rc=$?"
rm -f "$W/base.kld"
for f in "$O"/kld_*.log; do
  log "$(basename "$f" .log) PPL $(grep -m1 -oP 'Final estimate: PPL = \K[0-9.]+' "$f") PPL(Q) $(grep -m1 -oP 'Mean PPL\(Q\)\s*:\s*\K[0-9.]+' "$f") KLD $(grep -m1 -oP 'Mean\s+KLD:\s+\K[-0-9.]+' "$f") maxKLD $(grep -m1 -oP 'Maximum KLD:\s+\K[-0-9.]+' "$f") top1 $(grep -m1 -oP 'Same top p:\s+\K[0-9.]+' "$f")"
done
log "=== JOB DONE"
test -s "$O/bench_ink_pp_head_r1.jsonl"
