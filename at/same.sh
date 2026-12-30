#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# same result where the totals stay under 65,504: every token of 2 texts of 8,192 tokens, Gemma 4 E4B (heads of 256 and 512), next word distribution against the build before the change
set +e; . "$GITHUB_WORKSPACE/at/env.sh"; M="$W/models_at"; mkdir -p "$M"; F="$M/gemma-4-E4B-it-UD-Q4_K_XL.gguf"
curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$F" "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-UD-Q4_K_XL.gguf"; echo "3cf61de12daa015ee0f7b68e7b7c541405bf220e1e942bad8b47cab827d7df80  $F" | sha256sum -c - | tee -a "$O/job.log" || exit 2
P() { local n=$1 a=$2; shift 2; r $a llama-perplexity -m "$F" -ngl 99 -fa on -f "$GITHUB_WORKSPACE/at/wiki.txt" -c 8192 -b 512 -ub 512 --chunks 2 "$@" > "$O/ppl_$n.log" 2>&1 < /dev/null; log "$n rc=$? $(grep -aE 'Final estimate|Mean +KLD|Maximum KLD|Same top|same top' "$O/ppl_$n.log" | tr -s ' ' | tr '\n' ';')"; }
for x in "" N; do B="$W/kld$x.bin"; P write_base$x base$x --kl-divergence-base "$B"; ls -la "$B" | tee -a "$O/job.log"; P base$x-again base$x --kl-divergence-base "$B" --kl-divergence; P head$x head$x --kl-divergence-base "$B" --kl-divergence; rm -f "${B:?}"; done
rm -rf "${M:?}"; log "=== SAME DONE"
