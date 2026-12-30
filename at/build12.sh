#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Builds the ROCm library of the public llama.cpp fork three times for gfx1201 with the TheRock compiler
set +e
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/at"; A="$W/art"; I="$A/info"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128
P=fa7854976556acbdc01c60bf9cca74f94aee3cd4; H=0296f5edffe811b8e6a9d2d00d3ed45b92eacaf2
mkdir -p "$I" "$RR"; exec > >(tee -a "$I/build.log") 2>&1; t0=$(date +%s); echo "runner ${RUNNER_NAME:-?} nproc $(nproc)"
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja > "$I/pip.log" 2>&1; export PATH="$W/bvenv/bin:$PATH"
S="$W/src_l"; git init -q "$S"; for i in 1 2 3; do git -C "$S" fetch -q --depth 2 https://github.com/unslothai/llama.cpp.git $H && break; sleep 20; done
[ "$(git -C "$S" rev-parse FETCH_HEAD)" = $H ] && [ "$(git -C "$S" rev-parse FETCH_HEAD^)" = $P ] || { echo "FATAL: source"; exit 1; }
git -C "$S" checkout -q $H; git -C "$S" diff --stat $P $H | cat
python3 "$J/perfcases.py" "$S/tests/test-backend-ops/attention.cpp" && python3 "$J/grpcases.py" "$S" || { echo "FATAL: cases"; exit 1; }
curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1
CL="$RR/llvm/bin"; [ -x "$CL/clang" ] || CL="$RR/lib/llvm/bin"; [ -x "$CL/clang" ] || { echo "FATAL: TheRock $ROCM_VER has no clang"; exit 1; }
BC="$RR/lib/llvm/amdgcn/bitcode"; [ -d "$BC" ] || BC=$(dirname "$(find "$RR" -name ocml.bc | head -1)")
export HIP_PATH="$RR" ROCM_PATH="$RR" HIP_PLATFORM=amd HIP_CLANG_PATH="$CL" HIP_DEVICE_LIB_PATH="$BC" PATH="$RR/bin:$CL:$PATH" \
  LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib" LIBRARY_PATH="$RR/lib:$RR/lib64" CPATH="$RR/include"
# three libraries for discrete cards of the RX 9000 class: old = the commit below the pull request, b4096 = the pull request, vb = the pull request with its second commit; all with the launch log
cmake -S "$S" -B "$S/build12" -G Ninja -DGGML_CCACHE=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_RPATH=ON \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" -DCMAKE_CXX_FLAGS="-I$RR/include" -DGPU_TARGETS=gfx1201 \
  -DGGML_HIP=ON -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_HIP_ROCWMMA_FATTN=OFF > "$I/cmake12.log" 2>&1 || { echo "FATAL: cmake12"; tail -40 "$I/cmake12.log"; exit 2; }
arm12() { ninja -C "$S/build12" -j "$(nproc)" ggml-hip > "$I/ninja_$1.log" 2>&1; local rc=$?; echo "$1 rc=$rc after $(( $(date +%s) - t0 )) s, compiled $(grep -c 'Building HIP' "$I/ninja_$1.log")"; [ $rc = 0 ] || { grep -E "^FAILED:|error:" "$I/ninja_$1.log" | head; exit 3; }; mkdir -p "$W/bins/$1"; cp -P "$S"/build12/bin/libggml-hip.so* "$W/bins/$1/"; }
G=ggml/src/ggml-cuda/fattn-mma-f16.cuh
cells() { sed -i -E "s/^#define GGML_FA_VKQ_LOOP_CELLS [0-9]+/#define GGML_FA_VKQ_LOOP_CELLS $1/" "$S/$G"; [ "$(grep -c "^#define GGML_FA_VKQ_LOOP_CELLS $1$" "$S/$G")" = 1 ] || { echo "FATAL: cells"; exit 3; }; }
arm12 b4096; ( cd "$S" && git apply "$J/vb_final.patch" && grep -q vkq_private $G ) || { echo "FATAL: patch"; exit 3; }; arm12 vb; ( cd "$S" && git checkout -q $P -- $G ); arm12 old
sha256sum "$W"/bins/*/* | tee "$I/bin_sha.txt"; [ "$(sha256sum "$W"/bins/*/libggml-hip.so | awk '{print $1}' | sort -u | wc -l)" = 3 ] || { echo "FATAL: libraries are not three different ones"; exit 3; }
tar -C "$W/bins" -czf "$A/r9m_bins.tar.gz" b4096 vb old && echo "=== BUILD DONE $(( $(date +%s) - t0 )) s ==="
