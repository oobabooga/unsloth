#!/bin/bash
# build_linux.sh (fleet3 AMD): U_r11 = the composed round-11 tree (9c5f27b4 = wt_final2 49261c27 + the #650 HIP fix), HIP gfx1151,
# TheRock 10.3.0a20261128 (the nightly the published round-10 Linux release used), the release cmake flags (GPU_TARGETS gfx1151 only).
# No root: TheRock under $AMD_CI_WORK, cmake / ninja / patchelf from a venv. Output: $AMD_CI_WORK/art/u_r11_linux.tar.gz (llama-server +
# our own libs, RPATH $ORIGIN) and $AMD_CI_WORK/art/info/*. The ROCm runtime is NOT packed: the timing job overlays these files onto
# the round-10 release bundle, so the ROCm libs are byte-identical to U_r10.
set +e
export CCACHE_DISABLE=1  # some runners preset a ccache dir this user cannot write
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/f3"; A="$W/art"; I="$A/info"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128
mkdir -p "$I" "$RR"
exec > >(tee -a "$I/build.log") 2>&1
t0=$(date +%s)
echo "runner ${RUNNER_NAME:-?} nproc $(nproc)"; for t in cmake ninja git patchelf c++ g++ gcc python3; do echo "$t: $(command -v $t)"; done
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja patchelf > "$I/pip.log" 2>&1; export PATH="$W/bvenv/bin:$PATH"
cmake --version | head -1; ninja --version; patchelf --version
SRC="${F3_SRC:-$J/src_r11.tar.xz}"; SRC_SHA="${F3_SRC_SHA:-59979fc50ebadc44558871619688b6f9ed3172e3b7c73a32c108539e25f9370c}"  # reusable: another tarball + sha
echo "$(sha256sum "$SRC")" | tee "$I/src_sha.txt"
grep -q "$SRC_SHA" "$I/src_sha.txt" || { echo "FATAL: source tarball sha"; exit 1; }
curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1
CL="$RR/llvm/bin"; [ -x "$CL/clang" ] || CL="$RR/lib/llvm/bin"
[ -x "$CL/clang" ] || { echo "FATAL: TheRock $ROCM_VER has no clang"; exit 1; }
echo "TheRock $ROCM_VER in $(( $(date +%s) - t0 )) s, clang $CL: $("$CL/clang" --version | head -1)" | tee -a "$I/tools.txt"
BC="$RR/lib/llvm/amdgcn/bitcode"; [ -d "$BC" ] || BC=$(dirname "$(find "$RR" -name ocml.bc | head -1)")
export HIP_PATH="$RR" ROCM_PATH="$RR" HIP_PLATFORM=amd HIP_CLANG_PATH="$CL" HIP_DEVICE_LIB_PATH="$BC" PATH="$RR/bin:$CL:$PATH" \
  LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib" LIBRARY_PATH="$RR/lib:$RR/lib64" CPATH="$RR/include"
S="$W/src"; mkdir -p "$S" && tar -xJf "$SRC" -C "$S"
cmake -S "$S" -B "$S/build" -G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" \
  -DCMAKE_CXX_FLAGS="-I$RR/include" -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=${F3_TESTS:-OFF} -DGGML_HIP=ON -DGGML_OPENMP=OFF -DGGML_CUDA_FORCE_CUBLAS=OFF \
  -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF \
  -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_CCACHE=OFF > "$I/cmake.log" 2>&1 || { echo "FATAL: cmake"; tail -40 "$I/cmake.log"; exit 2; }
grep -E "^(GGML_HIP|GPU_TARGETS|AMDGPU_TARGETS|GGML_HIP_GRAPHS)[:=]" "$S/build/CMakeCache.txt" | tee -a "$I/tools.txt"
tb=$(date +%s)
ninja -C "$S/build" -j "$(nproc)" > "$I/ninja.log" 2>&1; rc=$?
echo "ninja rc=$rc in $(( $(date +%s) - tb )) s"
grep -E "^FAILED:" "$I/ninja.log" | sort -u | head -20
[ -x "$S/build/bin/llama-server" ] || { echo "FATAL: no llama-server"; grep -E "error:" "$I/ninja.log" | head -30; exit 3; }
P="$W/pack"; mkdir -p "$P"
( cd "$S/build/bin" && cp -a llama-server lib*.so* "$P/" && for x in test-backend-ops llama-perplexity; do [ "${F3_TESTS:-OFF}" = ON ] && [ -e "$x" ] && cp -a "$x" "$P/"; done; true )
( cd "$P" && for f in *; do [ -f "$f" ] && [ ! -L "$f" ] && patchelf --set-rpath '$ORIGIN' "$f" 2>/dev/null; done )
ls -la "$P" > "$I/pack_ls.txt"
tar -C "$P" -czf "$A/u_r11_linux.tar.gz" . && sha256sum "$A/u_r11_linux.tar.gz" | tee "$I/art_sha.txt"
"$P/llama-server" --version > "$I/version.txt" 2>&1; cat "$I/version.txt"
echo "=== BUILD DONE rc=$rc total $(( $(date +%s) - t0 )) s ==="
[ "$rc" = 0 ]
