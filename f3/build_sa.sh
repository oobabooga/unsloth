#!/bin/bash
# build_sa.sh: compile-only check of the standalone FA512 pin branch (c54a8968147b = ggml-org 88405c1af + pin-1216-hip-fa-wmma512-prefill)
# with TheRock 10.3.0a20261128 HIP, GPU_TARGETS gfx1100;gfx1201;gfx1151, targets ggml-hip + test-backend-ops (-j4), then
# test-backend-ops -o FLASH_ATTN_EXT on the gfx1151 here with GGML_HIP_FA_WMMA_512 unset and =1 (gfx1151 is outside the switch's scope).
set +e; export CCACHE_DISABLE=1
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/f3"; I="$W/out"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128
mkdir -p "$I" "$RR"; exec > >(tee -a "$I/build.log") 2>&1; t0=$(date +%s)
echo "runner ${RUNNER_NAME:-?} nproc $(nproc)"
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja > "$I/pip.log" 2>&1; export PATH="$W/bvenv/bin:$PATH"
sha256sum "$J/standalone.tar.xz" | tee "$I/src_sha.txt"; grep -q 0add372783506f093e06fc29668e7698597529010d1ee86165ca8638cd99a97f "$I/src_sha.txt" || { echo "FATAL: source sha"; exit 1; }
curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1
CL="$RR/llvm/bin"; [ -x "$CL/clang" ] || CL="$RR/lib/llvm/bin"; [ -x "$CL/clang" ] || { echo "FATAL: no clang"; exit 1; }
BC="$RR/lib/llvm/amdgcn/bitcode"; [ -d "$BC" ] || BC=$(dirname "$(find "$RR" -name ocml.bc | head -1)")
export HIP_PATH="$RR" ROCM_PATH="$RR" HIP_PLATFORM=amd HIP_CLANG_PATH="$CL" HIP_DEVICE_LIB_PATH="$BC" PATH="$RR/bin:$CL:$PATH" \
  LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib" LIBRARY_PATH="$RR/lib:$RR/lib64" CPATH="$RR/include"
S="$W/src"; mkdir -p "$S" && tar -xJf "$J/standalone.tar.xz" -C "$S"
cmake -S "$S" -B "$S/build" -G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" \
  -DCMAKE_CXX_FLAGS="-I$RR/include" -DCMAKE_BUILD_TYPE=Release "-DGPU_TARGETS=gfx1100;gfx1201;gfx1151" -DGGML_HIP=ON -DGGML_NATIVE=OFF -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_OPENSSL=OFF -DGGML_OPENMP=OFF > "$I/cmake.log" 2>&1 || { echo "FATAL: cmake"; tail -40 "$I/cmake.log"; exit 2; }
tb=$(date +%s); cmake --build "$S/build" -j4 --target ggml-hip test-backend-ops > "$I/ninja.log" 2>&1; rc=$?
echo "build rc=$rc in $(( $(date +%s) - tb )) s; error lines: $(grep -c 'error:' "$I/ninja.log"); warnings in fattn files: $(grep -E 'fattn(-wmma512|-mma-f16)?\.cu' "$I/ninja.log" | grep -c 'warning:')"
grep -E "error:|^FAILED:" "$I/ninja.log" | head -30
[ $rc = 0 ] || exit 3
echo "=== BUILD OK ==="
if [ "${SA_RUN_TBO:-1}" = 1 ]; then for e in unset 1; do E=""; [ $e = 1 ] && E=GGML_HIP_FA_WMMA_512=1
  env $E timeout 2400 "$S/build/bin/test-backend-ops" test -b ROCm0 -o FLASH_ATTN_EXT > "$I/tbo_$e.log" 2>&1; r=$?
  echo "tbo FLASH_ATTN_EXT $e rc=$r: $(grep -E 'tests passed' "$I/tbo_$e.log" | tail -1); FAIL lines $(grep -c FAIL "$I/tbo_$e.log")"; [ $r = 0 ] || rc=4; done; fi
echo "=== DONE rc=$rc total $(( $(date +%s) - t0 )) s ==="; [ $rc = 0 ]
