#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# made-up large cases, then all flash attention cases of test-backend-ops
set +e; . "$GITHUB_WORKSPACE/at/env.sh"
for a in old b4096 b8192 b2048; do r $a test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT -p large_sum=1 > "$O/large_$a.txt" 2>&1; log "LARGE $a rc=$? $(grep -a 'tests passed' "$O/large_$a.txt")"; grep -aE 'FLASH_ATTN_EXT\(' "$O/large_$a.txt" | grep -a FAIL | cut -c1-150 | tee -a "$O/job.log"; done
for a in b4096 b2048 b8192; do timeout 2400 bash -c '. "$GITHUB_WORKSPACE/at/env.sh"; r '$a' test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT' > "$O/all_$a.txt" 2>&1; log "ALL $a rc=$? $(grep -a 'tests passed' "$O/all_$a.txt")"; grep -aE 'FLASH_ATTN_EXT\(' "$O/all_$a.txt" | grep -a FAIL | cut -c1-200 | head -20 | tee -a "$O/job.log"; done
log "=== JOB DONE"
