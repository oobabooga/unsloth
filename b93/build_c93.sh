#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# build_c93.sh (o1 r75, row 93 AMD CI gfx1151 Linux HIP leg): r13h release source (b93/llama.cpp-source-b13171-mix-3671491.tar.gz,
# sha256 checked; public unslothai/llama.cpp run 50113622097) + 28-depth-mix-wide-prompt + 74a-depth-mix-norm-any, HIP gfx1151 with
# TheRock (same toolchain + flags as bundle 4's build_linux.sh, plus LLAMA_BUILD_TESTS=ON), GPU masked. Output
# $AMD_CI_WORK/art/c93_hip.tar.gz: llama-server, llama-bench, llama-perplexity, test-backend-ops, test-depth-mix-norm-gate + own libs
# (RPATH $ORIGIN; the ROCm runtime comes from the r13h release bundle in the gpu job).
set +e
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/b93"; A="$W/art"; I="$A/info"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128
mkdir -p "$I" "$RR"
exec > >(tee -a "$I/build.log") 2>&1
t0=$(date +%s)
echo "runner ${RUNNER_NAME:-?} nproc $(nproc)"
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja patchelf > "$I/pip.log" 2>&1; export PATH="$W/bvenv/bin:$PATH"
SRC="$J/llama.cpp-source-b13171-mix-3671491.tar.gz"; SRC_SHA=$(cut -d' ' -f1 "$SRC.sha256")
sha256sum "$SRC" | tee "$I/src_sha.txt"; grep -q "$SRC_SHA" "$I/src_sha.txt" || { echo "FATAL: source tarball sha"; exit 1; }
mkdir -p "$W/src" && tar -xzf "$SRC" -C "$W/src"; S=$(ls -d "$W"/src/*/ | head -1)
( cd "$S" && git apply --whitespace=nowarn "$J/28-depth-mix-wide-prompt.patch" && git apply --whitespace=nowarn "$J/74a-depth-mix-norm-any.patch" ) \
  && echo "patches 28 + 74a applied" | tee -a "$I/tools.txt" || { echo "FATAL: patch apply"; exit 2; }
grep -c "GGML_CUDA_DEPTH_MIX_NORM_ANY" "$S/ggml/src/ggml-cuda/depth-mix.cu" | sed 's/^/NORM_ANY marker count: /' | tee -a "$I/tools.txt"
( curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1 )
CL="$RR/llvm/bin"; [ -x "$CL/clang" ] || CL="$RR/lib/llvm/bin"
[ -x "$CL/clang" ] || { echo "FATAL: TheRock $ROCM_VER has no clang"; exit 1; }
echo "toolchain in $(( $(date +%s) - t0 )) s, clang: $("$CL/clang" --version | head -1)" | tee -a "$I/tools.txt"
COMMON="-DGGML_CCACHE=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON \
  -DGGML_OPENMP=OFF -DGGML_RPC=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DLLAMA_BUILD_NUMBER=13171"
unset CCACHE_DIR CCACHE_BASEDIR
BC="$RR/lib/llvm/amdgcn/bitcode"; [ -d "$BC" ] || BC=$(dirname "$(find "$RR" -name ocml.bc | head -1)")
(
  export HIP_PATH="$RR" ROCM_PATH="$RR" HIP_PLATFORM=amd HIP_CLANG_PATH="$CL" HIP_DEVICE_LIB_PATH="$BC" PATH="$RR/bin:$CL:$PATH" \
    LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib" LIBRARY_PATH="$RR/lib:$RR/lib64" CPATH="$RR/include"
  cmake -S "$S" -B "$S/build_hip" -G Ninja $COMMON -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" \
    -DCMAKE_CXX_FLAGS="-I$RR/include" -DGPU_TARGETS=gfx1151 -DGGML_HIP=ON -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_HIP_ROCWMMA_FATTN=OFF \
    > "$I/cmake_hip.log" 2>&1 || { echo "FATAL: cmake hip"; tail -40 "$I/cmake_hip.log"; exit 2; }
  grep -E "^(GGML_HIP|GPU_TARGETS|GGML_HIP_GRAPHS)[:=]" "$S/build_hip/CMakeCache.txt" | tee -a "$I/tools.txt"
  tb=$(date +%s); ninja -C "$S/build_hip" -j "$(nproc)" llama-server llama-perplexity llama-bench test-backend-ops test-depth-mix-norm-gate > "$I/ninja_hip.log" 2>&1
  echo "hip ninja rc=$? in $(( $(date +%s) - tb )) s"; grep -E "^FAILED:|error:" "$I/ninja_hip.log" | head -20
  ninja -C "$S/build_hip" -j "$(nproc)" > "$I/ninja_hip_all.log" 2>&1; echo "hip ninja all rc=$? (backend-DL CPU variants)"
)
B="$S/build_hip/bin"; P="$W/pack_hip"; mkdir -p "$P"
( cd "$B" && cp -a llama-server llama-perplexity llama-bench test-backend-ops test-depth-mix-norm-gate lib*.so* "$P/" )
( cd "$P" && for f in *; do [ -f "$f" ] && [ ! -L "$f" ] && patchelf --set-rpath '$ORIGIN' "$f" 2>/dev/null; done )
ls -la "$P" > "$I/pack_ls_hip.txt"
for f in llama-server test-backend-ops test-depth-mix-norm-gate; do [ -x "$P/$f" ] || { echo "FATAL: $f not built"; exit 3; }; done
tar -C "$P" -czf "$A/c93_hip.tar.gz" . && sha256sum "$A/c93_hip.tar.gz" | tee -a "$I/art_sha.txt"
"$P/test-depth-mix-norm-gate" | tee -a "$I/tools.txt"
echo "=== BUILD DONE total $(( $(date +%s) - t0 )) s ==="
[ -s "$A/c93_hip.tar.gz" ]
