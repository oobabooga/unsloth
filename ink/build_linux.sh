#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Inkling ROCm prefill A/B: the round-13b pin-set tree (b13171 + pr-set.r13b pins + op-count reconcile, ink/src_base.tar.xz,
# sha256 checked) built for HIP gfx1151 with TheRock (release cmake flags, static ggml), then ink/fix.patch (the #386 commit
# 4ada421e) applied and rebuilt incrementally in the same build dir. No GPU used. Outputs $AMD_CI_WORK/art/ink_bins.tar.gz.
set +e
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/ink"; A="$W/art"; I="$A/info"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128
mkdir -p "$I" "$RR"
exec > >(tee -a "$I/build.log") 2>&1
t0=$(date +%s)
echo "runner ${RUNNER_NAME:-?} nproc $(nproc)"
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja > "$I/pip.log" 2>&1; export PATH="$W/bvenv/bin:$PATH"
sha256sum "$J/src_base.tar.xz" "$J/fix.patch" | tee "$I/src_sha.txt"
grep -q 3f857fb316eb482327fb7a1c42a62ef23d19089b2def27e90865d1825fd6d4f2 "$I/src_sha.txt" || { echo "FATAL: source sha"; exit 1; }
grep -q f272adfd48ec613ab9e263a5ee483c3f43ef483fc41590e94b6264aee1a76fb4 "$I/src_sha.txt" || { echo "FATAL: patch sha"; exit 1; }
S="$W/src"; mkdir -p "$S" && tar -xJf "$J/src_base.tar.xz" -C "$S"
curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1
CL="$RR/llvm/bin"; [ -x "$CL/clang" ] || CL="$RR/lib/llvm/bin"
[ -x "$CL/clang" ] || { echo "FATAL: TheRock $ROCM_VER has no clang"; exit 1; }
BC="$RR/lib/llvm/amdgcn/bitcode"; [ -d "$BC" ] || BC=$(dirname "$(find "$RR" -name ocml.bc | head -1)")
export HIP_PATH="$RR" ROCM_PATH="$RR" HIP_PLATFORM=amd HIP_CLANG_PATH="$CL" HIP_DEVICE_LIB_PATH="$BC" PATH="$RR/bin:$CL:$PATH" \
  LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib" LIBRARY_PATH="$RR/lib:$RR/lib64" CPATH="$RR/include"
cmake -S "$S" -B "$S/build" -G Ninja -DGGML_CCACHE=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF \
  -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" -DCMAKE_CXX_FLAGS="-I$RR/include" -DGPU_TARGETS=gfx1151 \
  -DGGML_HIP=ON -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_HIP_ROCWMMA_FATTN=OFF > "$I/cmake.log" 2>&1 || { echo "FATAL: cmake"; tail -40 "$I/cmake.log"; exit 2; }
T="llama-bench llama-perplexity test-backend-ops"
ninja -C "$S/build" -j "$(nproc)" $T > "$I/ninja_base.log" 2>&1; echo "base ninja rc=$?"; grep -E "^FAILED:|error:" "$I/ninja_base.log" | head
mkdir -p "$W/bins/base" "$W/bins/head"; for t in $T; do cp "$S/build/bin/$t" "$W/bins/base/"; done
( cd "$S" && patch -p1 < "$J/fix.patch" ) || { echo "FATAL: patch"; exit 2; }
ninja -C "$S/build" -j "$(nproc)" $T > "$I/ninja_head.log" 2>&1; echo "head ninja rc=$?"; grep -c inkling2.cpp "$I/ninja_head.log" | sed 's/^/head rebuilt inkling2.cpp: /'
for t in $T; do cp "$S/build/bin/$t" "$W/bins/head/"; done
sha256sum "$W"/bins/*/* | tee "$I/bin_sha.txt"
tar -C "$W/bins" -czf "$A/ink_bins.tar.gz" base head && echo "=== BUILD DONE $(( $(date +%s) - t0 )) s ==="
[ -x "$W/bins/head/llama-bench" ] && [ -x "$W/bins/base/llama-bench" ]
