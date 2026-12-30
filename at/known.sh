#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# error of the attention alone against an answer known in FP64
set +e; . "$GITHUB_WORKSPACE/at/env.sh"
for a in $1; do ( export AT_LOG=1; r $a known ROCm0 $2 1 ) > "$O/known_$a.txt" 2>&1; log "$a rc=$? $(grep -c ^KNOWN "$O/known_$a.txt") rows, kernels: $(grep -ao 'AT_KERNEL [a-z]*' "$O/known_$a.txt" | sort | uniq -c | tr '\n' ' ')"; done
( export GGML_CUDA_FA_FP16_SUM=1; r b4096 known ROCm0 8192,98304 1 ) > "$O/known_switch.txt" 2>&1; log "switch rc=$?"
log "=== JOB DONE"
