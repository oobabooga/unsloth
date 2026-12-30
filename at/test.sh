#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# correctness on gfx1151: the large value cases on every library, the switches, then all flash attention cases of test-backend-ops
set +e; . "$GITHUB_WORKSPACE/at/env.sh"; T="r"; L="test -b ROCm0 -o FLASH_ATTN_EXT -p large_sum=1"
one() { local n=$1 a=$2; shift 2; ( for e in "$@"; do export "$e"; done; r $a test-backend-ops $L ) > "$O/large_$n.txt" 2>&1; log "LARGE $n rc=$? ok $(grep -ac ': .*OK' "$O/large_$n.txt") fail $(grep -ac 'FAIL' "$O/large_$n.txt") $(grep -aoE 'WMMA_512 launch[^)]*' "$O/large_$n.txt" | tail -1)"; grep -aE 'FLASH_ATTN_EXT\(' "$O/large_$n.txt" | sed 's/^/    /' | cut -c1-330 | tee -a "$O/job.log"; }
for a in base head baseN headN; do one $a $a; done
one head_fp16sum headN GGML_CUDA_FA_FP16_SUM=1
# error against the CPU (FP32 sums), the same numbers on every library: random keys and values, then flat texts whose total stays below 65,504 (values of 4)
for a in base head baseN headN; do for s in 1 2 3 4 5 6; do AT_ERR=1 AT_SEED=$s AT_SCALE=0.125 r $a test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT > "$O/err_${a}_$s.txt" 2>&1; echo "$a $s rc=$?" >> "$O/err_rc.txt"; done; done; sort "$O/err_rc.txt" | uniq -c | awk '{print $NF}' | sort | uniq -c | tee -a "$O/job.log"
python3 "$GITHUB_WORKSPACE/at/errsum.py" "$O" | tee "$O/errsum.txt"
if [ "${AT_ALL:-1}" = 1 ]; then
for a in head headN; do timeout 3000 bash -c '. "$GITHUB_WORKSPACE/at/env.sh"; r '$a' test-backend-ops test -b ROCm0 -o FLASH_ATTN_EXT' > "$O/all_$a.txt" 2>&1; log "ALL $a rc=$? $(grep -aE 'tests passed|Backend ROCm0' "$O/all_$a.txt" | tail -2 | tr '\n' ' ') fail lines $(grep -aE 'FLASH_ATTN_EXT\(' "$O/all_$a.txt" | grep -ac FAIL)"
  grep -aE 'FLASH_ATTN_EXT\(' "$O/all_$a.txt" | grep -a FAIL | cut -c1-300 | head -20 | tee -a "$O/job.log"; done
fi
log "=== TESTS DONE"
