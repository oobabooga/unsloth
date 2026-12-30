#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# error of the attention alone against an answer known in FP64: default kernels, and with the tile kernel forced where the matrix kernel would run
set +e; . "$GITHUB_WORKSPACE/at/env.sh"
( [ "$1" = tile ] && export AT_FORCE_TILE=1; export AT_LOG=1; r head known ROCm0 $2 1 16 ) > "$O/known_$1_$2.txt" 2>&1; log "$1 $2 rc=$? $(grep -c ^KNOWN "$O/known_$1_$2.txt") rows, kernels: $(grep -ao 'AT_KERNEL [a-z]*' "$O/known_$1_$2.txt" | sort | uniq -c | tr '\n' ' ')"
log "=== KNOWN DONE"
