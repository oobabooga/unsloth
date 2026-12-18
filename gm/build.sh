#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# build.sh (AMD CI, GPU masked): gm/src.tar.gz (sha256 checked; unslothai/llama.cpp r14e tree + #741 + #742 + the WIP AMD MMQ change)
# built for gfx1151 with AMD's public TheRock nightly, once per TEMP experiment variant GGML_MMQ_AMD_DBG (0 = the real code, 1 = global
# loads only in the first K iteration, 2 = no scale epilogue, 4 = no WMMA); variants rebuild only what includes mmq.cuh.
# Output $AMD_CI_WORK/art/gm_bins.tar.gz: pack_v{0,1,2,4} (bins + libs, RPATH $ORIGIN) and bench_blas.
set +e
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/gm"; A="$W/art"; I="$A/info"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128
mkdir -p "$I" "$RR"
exec > >(tee -a "$I/build.log") 2>&1
t0=$(date +%s); echo "runner ${RUNNER_NAME:-?} nproc $(nproc)"
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja patchelf > "$I/pip.log" 2>&1; export PATH="$W/bvenv/bin:$PATH"
SRC="$J/src.tar.gz"; sha256sum "$SRC" | cut -c1-64 > "$I/src_sha.txt"; cmp -s "$I/src_sha.txt" "$J/src.tar.gz.sha256" || { echo "FATAL: source sha"; exit 1; }
mkdir -p "$W/src" && tar -xzf "$SRC" -C "$W/src"; S="$W/src/llama.cpp"
( curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1 )
CL="$RR/lib/llvm/bin"; [ -x "$CL/clang" ] || CL="$RR/llvm/bin"; [ -x "$CL/clang" ] || { echo "FATAL: no clang"; exit 1; }
BC="$RR/lib/llvm/amdgcn/bitcode"; [ -d "$BC" ] || BC=$(dirname "$(find "$RR" -name ocml.bc | head -1)")
export HIP_PATH="$RR" ROCM_PATH="$RR" HIP_PLATFORM=amd HIP_CLANG_PATH="$CL" HIP_DEVICE_LIB_PATH="$BC" PATH="$RR/bin:$CL:$PATH" \
  LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib" LIBRARY_PATH="$RR/lib:$RR/lib64" CPATH="$RR/include"
COMMON="-DGGML_CCACHE=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON \
  -DGGML_OPENMP=OFF -DGGML_RPC=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF"
cmake -S "$S" -B "$S/b" -G Ninja $COMMON -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" -DCMAKE_CXX_FLAGS="-I$RR/include" \
  -DGPU_TARGETS=gfx1151 -DGGML_HIP=ON -DGGML_HIP_ROCWMMA_FATTN=OFF > "$I/cmake.log" 2>&1 || { echo "FATAL: cmake"; tail -30 "$I/cmake.log"; exit 2; }
pack() { local v=$1 P="$W/pack_v$1"; mkdir -p "$P"; ( cd "$S/b/bin" && cp -a $2 lib*.so* "$P/" ); ( cd "$P" && for f in *; do [ -f "$f" ] && [ ! -L "$f" ] && patchelf --set-rpath '$ORIGIN' "$f" 2>/dev/null; done ); }
cp "$S/ggml/src/ggml-cuda/mmq.cuh" "$W/mmq.cuh.orig"
for v in 0 16 16np 48 0np; do
  n=${v%np}; cp "$W/mmq.cuh.orig" "$S/ggml/src/ggml-cuda/mmq.cuh"
  sed -i "s/^#define GGML_MMQ_AMD_DBG [0-9]*/#define GGML_MMQ_AMD_DBG $n/" "$S/ggml/src/ggml-cuda/mmq.cuh"
  [ "$n" != "$v" ] && sed -i '0,/^#pragma once/s//#pragma once\n#define GGML_HIP_NO_MMQ_PREBIAS/' "$S/ggml/src/ggml-cuda/mmq.cuh"
  grep -m2 -E "^#define GGML_(MMQ_AMD_DBG|HIP_NO_MMQ_PREBIAS)" "$S/ggml/src/ggml-cuda/mmq.cuh"
  T="test-mmq-amd"; { [ $v = 0 ] || [ $v = 16 ]; } && T="test-mmq-amd test-backend-ops llama-bench"
  tb=$(date +%s); ninja -C "$S/b" -j "$(nproc)" $T > "$I/ninja_v$v.log" 2>&1; rc=$?
  echo "variant $v ninja rc=$rc in $(( $(date +%s) - tb )) s"; grep -E "^FAILED:|error:" "$I/ninja_v$v.log" | head -10
  [ $rc = 0 ] || { [ $v = 0 ] && exit 3; continue; }
  pack $v "$T"
done
"$CL/clang++" -x hip --offload-arch=gfx1151 -O2 -I"$RR/include" "$J/bench_blas.cpp" -o "$W/pack_v0/bench_blas" -L"$RR/lib" -lrocblas -lamdhip64 > "$I/bench_blas.log" 2>&1; echo "bench_blas rc=$?"
tar -C "$W" -czf "$A/gm_bins.tar.gz" $(cd "$W" && ls -d pack_v*) && sha256sum "$A/gm_bins.tar.gz" | tee -a "$I/art_sha.txt"
echo "=== BUILD DONE total $(( $(date +%s) - t0 )) s ==="
[ -s "$A/gm_bins.tar.gz" ]
