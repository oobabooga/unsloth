#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# build_linux.sh (bundle 4, 12-17): round-13 candidate tree (wt_pinsim_b13171_s_v2noTL 3e221285dd0d + the local GGML_OP_COUNT
# 102 -> 103 bump, b4/src_r13_3e2212_op103.tar.xz, sha256 checked) + o1 r53 53-qsa-pool-reserve-unshared.llama.patch (env-switched,
# default off), built twice on this runner with no GPU: HIP gfx1151 (TheRock 10.3.0a20261128, release cmake flags, as fleet5 l1b) and
# Vulkan (LunarG SDK 1.4.357.0 tarball, the release's SDK version). Outputs $AMD_CI_WORK/art/b4_hip.tar.gz (llama-server,
# llama-perplexity, llama-bench + own libs, RPATH $ORIGIN; ROCm runtime NOT packed: overlaid onto the r13b release bundle) and
# $AMD_CI_WORK/art/b4_vk.tar.gz (complete Vulkan bin dir; system libvulkan.so.1 at run time).
set +e
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/b4"; A="$W/art"; I="$A/info"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128; VKV=1.4.357.0
mkdir -p "$I" "$RR"
exec > >(tee -a "$I/build.log") 2>&1
t0=$(date +%s)
echo "runner ${RUNNER_NAME:-?} nproc $(nproc)"; for t in cmake ninja git patchelf c++ gcc python3; do echo "$t: $(command -v $t)"; done
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja patchelf > "$I/pip.log" 2>&1; export PATH="$W/bvenv/bin:$PATH"
cmake --version | head -1; ninja --version
SRC="$J/src_r13_3e2212_op103.tar.xz"; SRC_SHA=51c33f81b72ce2c88bf978f957133ac21085ffcb52597119804bbb621d07e485
sha256sum "$SRC" | tee "$I/src_sha.txt"; grep -q "$SRC_SHA" "$I/src_sha.txt" || { echo "FATAL: source tarball sha"; exit 1; }
S="$W/src"; mkdir -p "$S" && tar -xJf "$SRC" -C "$S"
grep -n "GGML_OP_COUNT == 103" "$S/ggml/src/ggml.c" | tee -a "$I/tools.txt"
( cd "$S" && git apply --whitespace=nowarn "$J/53-qsa-pool-reserve-unshared.llama.patch" ) && echo "patch 53 applied" | tee -a "$I/tools.txt" \
  || { echo "FATAL: patch 53"; exit 2; }
grep -c "LLAMA_QSA_POOL_RESERVE_UNSHARED" "$S/src/llama-memory-hybrid-idx.cpp" | sed 's/^/53 marker count: /' | tee -a "$I/tools.txt"
# ---- toolchains (in parallel): TheRock clang + HIP, LunarG Vulkan SDK
( curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1 ) &
P1=$!
( mkdir -p "$W/vksdk" && curl -sfL --retry 3 "https://sdk.lunarg.com/sdk/download/$VKV/linux/vulkansdk-linux-x86_64-$VKV.tar.xz" | tar -xJf - -C "$W/vksdk" ) &
P2=$!
wait $P1; wait $P2
CL="$RR/llvm/bin"; [ -x "$CL/clang" ] || CL="$RR/lib/llvm/bin"
[ -x "$CL/clang" ] || { echo "FATAL: TheRock $ROCM_VER has no clang"; exit 1; }
echo "toolchains in $(( $(date +%s) - t0 )) s, clang: $("$CL/clang" --version | head -1)" | tee -a "$I/tools.txt"
VKS=$(dirname "$(dirname "$(find "$W/vksdk" -path '*x86_64/bin/glslc' | head -1)")")
echo "vulkan sdk: $VKS glslc=$([ -x "$VKS/bin/glslc" ] && echo yes || echo no)" | tee -a "$I/tools.txt"
pack() {  # pack DIR NAME: binaries + own libs, RPATH $ORIGIN
  local B="$1" N="$2" P="$W/pack_$2"; mkdir -p "$P"
  ( cd "$B" && cp -a llama-server llama-perplexity llama-bench lib*.so* "$P/" 2>/dev/null )
  ( cd "$P" && for f in *; do [ -f "$f" ] && [ ! -L "$f" ] && patchelf --set-rpath '$ORIGIN' "$f" 2>/dev/null; done )
  ls -la "$P" > "$I/pack_ls_$N.txt"
  tar -C "$P" -czf "$A/b4_$N.tar.gz" . && sha256sum "$A/b4_$N.tar.gz" | tee -a "$I/art_sha.txt"
}
COMMON="-DGGML_CCACHE=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF \
  -DGGML_OPENMP=OFF -DGGML_RPC=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DLLAMA_BUILD_NUMBER=13171"
unset CCACHE_DIR CCACHE_BASEDIR
# ---- HIP
BC="$RR/lib/llvm/amdgcn/bitcode"; [ -d "$BC" ] || BC=$(dirname "$(find "$RR" -name ocml.bc | head -1)")
(
  export HIP_PATH="$RR" ROCM_PATH="$RR" HIP_PLATFORM=amd HIP_CLANG_PATH="$CL" HIP_DEVICE_LIB_PATH="$BC" PATH="$RR/bin:$CL:$PATH" \
    LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib" LIBRARY_PATH="$RR/lib:$RR/lib64" CPATH="$RR/include"
  cmake -S "$S" -B "$S/build_hip" -G Ninja $COMMON -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" \
    -DCMAKE_CXX_FLAGS="-I$RR/include" -DGPU_TARGETS=gfx1151 -DGGML_HIP=ON -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_HIP_ROCWMMA_FATTN=OFF \
    > "$I/cmake_hip.log" 2>&1 || { echo "FATAL: cmake hip"; tail -40 "$I/cmake_hip.log"; exit 2; }
  grep -E "^(GGML_HIP|GPU_TARGETS|GGML_HIP_GRAPHS)[:=]" "$S/build_hip/CMakeCache.txt" | tee -a "$I/tools.txt"
  tb=$(date +%s); ninja -C "$S/build_hip" -j "$(nproc)" llama-server llama-perplexity llama-bench > "$I/ninja_hip.log" 2>&1; rc=$?
  echo "hip ninja rc=$rc in $(( $(date +%s) - tb )) s"; grep -E "^FAILED:|error:" "$I/ninja_hip.log" | head -20
  # backend-DL: the per-variant CPU libs and libggml-hip are separate targets
  ninja -C "$S/build_hip" -j "$(nproc)" > "$I/ninja_hip_all.log" 2>&1; echo "hip ninja all rc=$?"
)
[ -x "$S/build_hip/bin/llama-server" ] && pack "$S/build_hip/bin" hip || echo "HIP BUILD FAILED"
# ---- Vulkan (same compiler)
(
  export VULKAN_SDK="$VKS" PATH="$VKS/bin:$PATH" LD_LIBRARY_PATH="$VKS/lib:${LD_LIBRARY_PATH:-}"
  cmake -S "$S" -B "$S/build_vk" -G Ninja $COMMON -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" -DGGML_VULKAN=ON \
    -DVulkan_INCLUDE_DIR="$VKS/include" -DVulkan_LIBRARY="$VKS/lib/libvulkan.so" -DVulkan_GLSLC_EXECUTABLE="$VKS/bin/glslc" \
    > "$I/cmake_vk.log" 2>&1 || { echo "FATAL: cmake vk"; tail -40 "$I/cmake_vk.log"; exit 2; }
  tb=$(date +%s); ninja -C "$S/build_vk" -j "$(nproc)" > "$I/ninja_vk.log" 2>&1; rc=$?
  echo "vk ninja rc=$rc in $(( $(date +%s) - tb )) s"; grep -E "^FAILED:|error:" "$I/ninja_vk.log" | head -20
)
[ -x "$S/build_vk/bin/llama-server" ] && pack "$S/build_vk/bin" vk || echo "VULKAN BUILD FAILED"
for n in hip vk; do [ -x "$W/pack_$n/llama-server" ] && { echo "$n: $(LD_LIBRARY_PATH="$W/pack_$n:$RR/lib" "$W/pack_$n/llama-server" --version 2>&1 | head -2 | tr '\n' ' ')"; strings "$W/pack_$n/libllama.so"* 2>/dev/null | grep -c LLAMA_QSA_POOL_RESERVE_UNSHARED | sed "s/^/$n libllama 53 string count: /"; }; done | tee -a "$I/tools.txt"
echo "=== BUILD DONE total $(( $(date +%s) - t0 )) s ==="
[ -s "$A/b4_hip.tar.gz" ]
