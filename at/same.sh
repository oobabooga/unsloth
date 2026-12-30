#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# same result where the totals stay under 65,504: every token of 2 texts of 8,192 tokens, Gemma 4 E4B (heads of 256 and 512), next word distribution against the build before the change
set +e; . "$GITHUB_WORKSPACE/at/env.sh"; M="$W/models_at"; mkdir -p "$M"; F="$M/gemma-4-E4B-it-UD-Q4_K_XL.gguf"
curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$F" "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-UD-Q4_K_XL.gguf"; echo "3cf61de12daa015ee0f7b68e7b7c541405bf220e1e942bad8b47cab827d7df80  $F" | sha256sum -c - | tee -a "$O/job.log" || exit 2
# attempt 2: which build is nearer to attention without the flash kernels (softmax and sums in FP32, -fa off)? 4 texts of 8,192 tokens; -ub 256 = size of harmless differences
P() { local n=$1 a=$2; shift 2; r $a llama-perplexity -m "$F" -ngl 99 -f "$GITHUB_WORKSPACE/at/wiki.txt" -c 8192 -b 512 --chunks 4 "$@" > "$O/ppl_$n.log" 2>&1 < /dev/null; log "$n rc=$? $(grep -aE 'Final estimate|Mean PPL|Mean +KLD|Maximum KLD|99.9% +KLD|Median +KLD|Same top p:' "$O/ppl_$n.log" | tr -s ' ' | tr '\n' ';')"; }
B="$W/ref.bin"; C=(--kl-divergence-base "$B" --kl-divergence)
P ref head -fa off -ub 512 --kl-divergence-base "$B"
P ref-ub256 head -fa off -ub 256 "${C[@]}"
for a in base head baseN headN; do P $a $a -fa on -ub 512 "${C[@]}"; P $a-ub256 $a -fa on -ub 256 "${C[@]}"; done
rm -f "${B:?}"; rm -rf "${M:?}"; log "=== SAME DONE"
