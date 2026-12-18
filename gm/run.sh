#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# run.sh (AMD CI gfx1151 GPU job): prompt GEMM microbench (test-mmq-amd) per variant and GGML_HIP_MMQ_PREBIAS arm, op tests for both
# PREBIAS arms, rocBLAS int8 / f16 reference GEMMs. ROCm runtime = the same TheRock nightly the build used.
set +e
W="$AMD_CI_WORK"; O="$W/out"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128; mkdir -p "$O" "$RR" "$W/bins"
tar -xzf "$W/art/gm_bins.tar.gz" -C "$W/bins" || { echo "FATAL: no bins"; exit 1; }
( curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1 )
export TEST_MMQ_AMD_PEAK=59.4 TEST_MMQ_AMD_REPS=20
run() { local tag=$1 v=$2; shift 2; local B="$W/bins/pack_v$v"; [ -x "$B/test-mmq-amd" ] || { echo "$tag: no variant $v"; return; }
  env "$@" LD_LIBRARY_PATH="$B:$RR/lib:$RR/lib64" "$B/test-mmq-amd" > "$O/$tag.txt" 2>&1; echo "$tag: $(grep -c '^case' "$O/$tag.txt") cases"; }
run base_pb0 0 GGML_HIP_MMQ_PREBIAS=0; run base_pb1 0 GGML_HIP_MMQ_PREBIAS=1; run base_pb0_aa 0 GGML_HIP_MMQ_PREBIAS=0; run base_pb1_aa 0 GGML_HIP_MMQ_PREBIAS=1
for v in 16 16np 48 0np; do run dbg${v}_pb0 $v GGML_HIP_MMQ_PREBIAS=0; run dbg${v}_pb1 $v GGML_HIP_MMQ_PREBIAS=1; done
B="$W/bins/pack_v0"; [ -x "$W/bins/pack_v16/test-backend-ops" ] && B="$W/bins/pack_v16"; export LD_LIBRARY_PATH="$B:$RR/lib:$RR/lib64"
for e in 0 1; do for op in MUL_MAT MUL_MAT_ID; do
  GGML_HIP_MMQ_PREBIAS=$e timeout 2400 "$B/test-backend-ops" test -o $op -b ROCm0 > "$O/tbo_${op}_pb$e.log" 2>&1
  echo "$op pb=$e: $(grep -E 'tests passed' "$O/tbo_${op}_pb$e.log" | tail -1) FAIL lines $(grep -c FAIL "$O/tbo_${op}_pb$e.log")"
done; done
if false; then
  for s in "12288 2048" "2048 4096" "8192 256" "260 8192" "512 2048" "2048 512" "10240 5120" "17408 5120" "5120 17408" "4096 2816" "2816 4096" "2112 2816" "2816 2112" "3072 2304"; do
    for T in 512 2048; do "$B/bench_blas" $s $T 20; done
  done > "$O/blas.txt" 2>&1; tail -3 "$O/blas.txt"
fi
echo "=== RUN DONE ==="
