#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# NemoChonk small-K mul_mat correctness rerun (row 246 e2): the shipped r14.2 release source (b13171-mix-036ab38, nc/src_base.tar.xz, sha256 checked)
# built for HIP gfx1151 with TheRock (static ggml), then nc/fix.patch (port of ggml-org#35314) applied and rebuilt in the
# same build dir (head), then nc/instr.patch (trace counter + kill switch, env-gated) on top (headtrace). No GPU used.
set +e
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/nc"; A="$W/art"; I="$A/info"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128
mkdir -p "$I" "$RR"
exec > >(tee -a "$I/build.log") 2>&1
t0=$(date +%s)
echo "runner ${RUNNER_NAME:-?} nproc $(nproc)"
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja > "$I/pip.log" 2>&1; export PATH="$W/bvenv/bin:$PATH"
sha256sum "$J/src_base.tar.xz" "$J/fix.patch" "$J/instr.patch" "$J/ref.patch" | tee "$I/src_sha.txt"
grep -q 20f8199568b39c34f8ff7298e138f8f478c9e7596738d1e2921892724b7ed9d5 "$I/src_sha.txt" || { echo "FATAL: source sha"; exit 1; }
grep -q 7a1881cbe5bc8d788848c1047516eab9817be2d7ec3caea16eaa13d4b36e6a0e "$I/src_sha.txt" || { echo "FATAL: patch sha"; exit 1; }
grep -q b0d0f5343a3c6fe4fce0e5e5d6e0c55c5748f076ae326a3148e7a110ab2a1840 "$I/src_sha.txt" || { echo "FATAL: instr sha"; exit 1; }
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
T="llama-completion llama-perplexity llama-server"; T0="llama-completion llama-perplexity"
ninja -C "$S/build" -j "$(nproc)" $T0 > "$I/ninja_base.log" 2>&1; echo "core rc=$?"; ninja -C "$S/build" -j "$(nproc)" llama-server >> "$I/ninja_base.log" 2>&1; echo "base ninja rc=$?"; grep -E "^FAILED:|error:" "$I/ninja_base.log" | head
mkdir -p "$W/bins/base" "$W/bins/head" "$W/bins/headtrace" "$W/bins/baseref"; for t in $T; do [ -e "$S/build/bin/$t" ] && cp "$S/build/bin/$t" "$W/bins/base/"; done
( cd "$S" && patch -p1 < "$J/ref.patch" ) || { echo "FATAL: ref patch"; exit 2; }
ninja -C "$S/build" -j "$(nproc)" $T0 > "$I/ninja_ref.log" 2>&1; echo "core rc=$?"; ninja -C "$S/build" -j "$(nproc)" llama-server >> "$I/ninja_ref.log" 2>&1; echo "baseref ninja rc=$?"; grep -E "^FAILED:|error:" "$I/ninja_ref.log" | head
for t in $T; do [ -e "$S/build/bin/$t" ] && cp "$S/build/bin/$t" "$W/bins/baseref/"; done
( cd "$S" && patch -p1 < "$J/fix.patch" ) || { echo "FATAL: patch"; exit 2; }
cmake -S "$S" -B "$S/build" > "$I/cmake_head.log" 2>&1   # re-glob: mm-small-k.cu is a new source file
ninja -C "$S/build" -j "$(nproc)" $T0 > "$I/ninja_head.log" 2>&1; echo "core rc=$?"; ninja -C "$S/build" -j "$(nproc)" llama-server >> "$I/ninja_head.log" 2>&1; echo "head ninja rc=$?"; grep -E "^FAILED:|error:" "$I/ninja_head.log" | head
grep -c 'mm-small-k.cu' "$I/ninja_head.log" | sed 's/^/head compiled mm-small-k.cu lines: /'
for t in $T; do [ -e "$S/build/bin/$t" ] && cp "$S/build/bin/$t" "$W/bins/head/"; done
( cd "$S" && patch -p1 < "$J/instr.patch" ) || { echo "FATAL: instr patch"; exit 2; }
ninja -C "$S/build" -j "$(nproc)" $T0 > "$I/ninja_trace.log" 2>&1; echo "core rc=$?"; ninja -C "$S/build" -j "$(nproc)" llama-server >> "$I/ninja_trace.log" 2>&1; echo "headtrace ninja rc=$?"; grep -E "^FAILED:|error:" "$I/ninja_trace.log" | head
for t in $T; do [ -e "$S/build/bin/$t" ] && cp "$S/build/bin/$t" "$W/bins/headtrace/"; done
sha256sum "$W"/bins/*/* | tee "$I/bin_sha.txt"
tar -C "$W/bins" -czf "$A/nc_bins.tar.gz" base baseref head headtrace && echo "=== BUILD DONE $(( $(date +%s) - t0 )) s ==="
for a in base baseref head headtrace; do for t in llama-completion llama-perplexity; do [ -x "$W/bins/$a/$t" ] || { echo "FATAL: missing $a/$t"; exit 3; }; done; done
[ -x "$W/bins/head/llama-server" ] || echo "WARN: no llama-server (chat step falls back to llama-completion --ignore-eos)"
! cmp -s "$W/bins/base/llama-perplexity" "$W/bins/head/llama-perplexity"
