#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# GPU job, one gfx1151 runner, correctness only (no timing): stock r14.2 (base) vs r14.2 + port of ggml-org#35314 (head),
# NemoChonk-Nano UD-Q4_K_XL. Reference arm "ref" = base + LLAMA_NC_HC_PEDANTIC=1 (nc/ref.patch: the hyper-connection products
# ask for exact F32 / pedantic through the stock path). (1) greedy chat decode via llama-server + the GGUF chat template,
# 3 prompts x {natural stop, ignore_eos}, 192 tokens: ref, ref2 (A/A), base, head, kill (headtrace + DISABLE); (2) KLD on a
# wikitext-2 slice, 16 chunks x ctx 512, vs ref logits: ref2 (A/A), base, head, headped, kill, killped.
set +e
W="$AMD_CI_WORK"; O="$W/out"; RR="$W/rocm"; J="$GITHUB_WORKSPACE/nc"; ROCM_VER=10.3.0a20261128; mkdir -p "$O" "$RR" "$W/bins"
log() { echo "[$(date +%T)] $*" | tee -a "$O/job.log"; }
tar xzf "$W/art/nc_bins.tar.gz" -C "$W/bins" || { log "no binaries"; exit 2; }
curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1
export LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib"
log "start; $(free -g | sed -n 2p); $(df -h "$W" | tail -1)"
sha256sum "$J/wiki.txt" | tee -a "$O/job.log"
M="$W/models_nc"; mkdir -p "$M"; REV=230bd63684ec5070de38c6feecec8ce2767de429; B="https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/$REV/UD-Q4_K_XL"
F1="$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"; F2="$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf"
curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$F1" "$B/$(basename "$F1")" & p1=$!
curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$F2" "$B/$(basename "$F2")" & p2=$!
wait $p1; wait $p2
printf '%s  %s\n%s  %s\n' acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d "$F1" c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4 "$F2" | sha256sum -c - | tee -a "$O/job.log" || { log "model sha mismatch"; exit 2; }
log "model ok; $(free -g | sed -n 2p)"
# arm -> binary dir + env
# ref/ref2 = base + LLAMA_NC_HC_PEDANTIC=1 (exact F32 hyper-connection products through the stock path) = the reference
armbin() { case $1 in base|cpu|cpu2|baseub) echo base;; headub) echo head;; ref|ref2) echo baseref;; head|headped) echo head;; kill|killped) echo headtrace;; esac; }
armenv() { case $1 in ref|ref2|headped) echo "LLAMA_NC_HC_PEDANTIC=1";; kill) echo "GGML_CUDA_MM_SMALL_K_DISABLE=1";; killped) echo "GGML_CUDA_MM_SMALL_K_DISABLE=1 LLAMA_NC_HC_PEDANTIC=1";; *) echo "X_NC_ARM=$1";; esac; }
# baseub/headub = -ub 128 (a different MMQ / FA tiling: the numerical-noise floor of a harmless reordering)
# chat comparison done in attempt 2 (run 50709046378); attempt 3 = KLD vs a CPU-only reference
# (3) KLD on wikitext slice
PPL() { local a=$1; shift; local dev=(-ngl 99) ub=512; case $a in baseub|headub) ub=128;; esac; case $a in cpu|cpu2) dev=(-ngl 0 -dev none --no-op-offload -t "$(nproc)");; esac
  env $(armenv $a) timeout 3000 "$W/bins/$(armbin $a)/llama-perplexity" -m "$F1" "${dev[@]}" -fa on -f "$J/wiki.txt" -c 512 --chunks 16 -b 512 -ub $ub "$@" > "$O/ppl_$a.log" 2>&1 < /dev/null; log "ppl $a rc=$?"; }
PPL cpu --kl-divergence-base "$W/kld_base.bin"
ls -la "$W/kld_base.bin" | tee -a "$O/job.log"
grep -a -E "load_tensors|ROCm0|CPU_Mapped|offload" "$O/ppl_cpu.log" | head -8 | tee -a "$O/job.log"
for a in base head kill ref baseub headub cpu2; do PPL $a --kl-divergence-base "$W/kld_base.bin" --kl-divergence; done
for a in cpu base head kill ref baseub headub cpu2; do
  log "== ppl $a: $(grep -a -E 'Final estimate|Mean PPL\(Q\)|Mean +KLD|Maximum KLD|99\.9% +KLD|Same top p|RMS Δp|MM_SMALL_K_TRACE total' "$O/ppl_$a.log" | tr -s ' ' | tr '\n' ';')"
done
rm -f "$W/kld_base.bin"
log "=== JOB DONE"
test -s "$O/ppl_head.log"
