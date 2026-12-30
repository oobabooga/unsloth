#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# part 1: attention with 4 query heads per K/V head, 512 queries: the matrix kernel (default, one FP16 sum) and the tile kernel (forced, FP32 total) against the processor (FP32 sums)
set +e; . "$GITHUB_WORKSPACE/at/env.sh"
for kv in 4096 8192 16384 32768 65536 98304; do for sc in 1 0.5 0.25 0.125 0.03125; do for f in default tile; do
  n="$O/grp_${f}_${kv}_${sc}.txt"; ( [ $f = tile ] && export AT_FORCE_TILE=1; export AT_GRP=1 AT_ERR=1 AT_LOG=1 AT_SEED=1 AT_KV=$kv AT_SCALE=$sc; r head test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT ) > "$n" 2>&1; echo "rc=$?" >> "$n"; done; done; done
python3 "$GITHUB_WORKSPACE/at/grpsum.py" "$O" | tee "$O/grpsum.txt"; log "=== OPS DONE"
