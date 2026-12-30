#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# correctness on gfx1151: the large value cases on every library, the switches, then all flash attention cases of test-backend-ops
set +e; . "$GITHUB_WORKSPACE/at/env.sh"; T="r"; L="test -b ROCm0 -o FLASH_ATTN_EXT -p large_sum=1"
one() { local n=$1 a=$2; shift 2; ( for e in "$@"; do export "$e"; done; r $a test-backend-ops $L ) > "$O/large_$n.txt" 2>&1; log "LARGE $n rc=$? ok $(grep -ac ': .*OK' "$O/large_$n.txt") fail $(grep -ac 'FAIL' "$O/large_$n.txt") $(grep -aoE 'WMMA_512 launch[^)]*' "$O/large_$n.txt" | tail -1)"; grep -aE 'FLASH_ATTN_EXT\(' "$O/large_$n.txt" | sed 's/^/    /' | cut -c1-330 | tee -a "$O/job.log"; }
for a in base head baseN headN; do one $a $a; done
one head_fp16sum headN GGML_CUDA_FA_FP16_SUM=1
one base_wmma512 base GGML_HIP_FA_WMMA_512=1; one head_wmma512 head GGML_HIP_FA_WMMA_512=1
if [ "${AT_ALL:-1}" = 1 ]; then
for a in head headN base; do timeout 3000 bash -c '. "$GITHUB_WORKSPACE/at/env.sh"; r '$a' test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT' > "$O/all_$a.txt" 2>&1; log "ALL $a rc=$? $(grep -aE 'tests passed|Backend ROCm0' "$O/all_$a.txt" | tail -2 | tr '\n' ' ') fail lines $(grep -aE 'FLASH_ATTN_EXT\(' "$O/all_$a.txt" | grep -ac FAIL)"
  grep -aE 'FLASH_ATTN_EXT\(' "$O/all_$a.txt" | grep -a FAIL | cut -c1-300 | head -20 | tee -a "$O/job.log"; done
GGML_HIP_FA_WMMA_512=1 timeout 3000 bash -c '. "$GITHUB_WORKSPACE/at/env.sh"; r head test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT -p hs[a-z_]*=512' > "$O/all_head_wmma512.txt" 2>&1; log "ALL head_wmma512 (heads of 512) rc=$? $(grep -a 'tests passed' "$O/all_head_wmma512.txt")"
fi
log "=== TESTS DONE"
