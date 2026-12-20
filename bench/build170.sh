#!/bin/bash
# build170.sh WORK SRC_TGZ PATCH: o1 r170a build on the AMD CI gfx1151 runner. Public r14.2 release source
# (llama.cpp-source-b13171-mix-036ab38.tar.gz, sha256 checked by the caller) + 170a-moe-reduce-col-grid.patch, HIP gfx1151,
# targets llama-server + test-backend-ops. One binary serves both arms (switch unset = the stock code path).
# Toolchain: /opt/rocm when it has clang++ + hip/hipblas cmake configs, else TheRock ROCm wheels (repo.amd.com gfx1151 index).
# Writes $WORK/out/build.json (bin dir, rocm lib dir, toolchain, timings) and prints BUILD170_OK / BUILD170_FAIL.
set -uo pipefail
W=$1; TGZ=$2; P=$3; O=$W/out; S=$W/src170; B=$W/build170
mkdir -p "$O"; LOG=$O/build170.log; : > "$LOG"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
fail() { say "BUILD170_FAIL: $*"; for f in "$B.cmake.log" "$B.build.log"; do [ -s "$f" ] && { echo "== tail $f"; tail -n 80 "$f"; } | tee -a "$LOG"; done; exit 1; }
t0=$SECONDS
rm -rf "$S" && mkdir -p "$S" && tar xzf "$TGZ" -C "$S" --strip-components=1 || fail untar
(cd "$S" && git init -q && git apply --whitespace=error-all "$P") || fail "git apply 170a"
say "patch sha256 $(sha256sum "$P" | cut -c1-64)"
grep -q GGML_CUDA_MOE_REDUCE_COL_GRID "$S/ggml/src/ggml-cuda/moe-weighted-reduction.cu" || fail "switch missing from source"
grep -q "test_moe_reduce(2048, 8, 1024)" "$S/tests/test-backend-ops.cpp" || fail "170a test cases missing"
TOOL=""
if [ -x /opt/rocm/lib/llvm/bin/clang++ ] && ls /opt/rocm/lib/cmake/hip/hip-config.cmake /opt/rocm/lib/cmake/hipblas/hipblas-config.cmake >/dev/null 2>&1; then
  R=/opt/rocm; TOOL=opt_rocm
else
  say "no usable /opt/rocm dev toolchain ($(ls -d /opt/rocm/lib/cmake/* 2>/dev/null | head -20 | tr '\n' ' ')); TheRock wheels"
  python3 -m venv "$W/venv_rocm" || fail "venv_rocm"
  "$W/venv_rocm/bin/python" -m pip install -q --upgrade pip >> "$LOG" 2>&1
  "$W/venv_rocm/bin/python" -m pip install -q --index-url https://repo.amd.com/rocm/whl/gfx1151/ "rocm[libraries,devel]" >> "$LOG" 2>&1 || fail "rocm pip"
  export PATH="$W/venv_rocm/bin:$PATH"
  rocm-sdk init >> "$LOG" 2>&1 || true
  R=$(rocm-sdk path --root) || fail "rocm-sdk path"; TOOL="therock_$(rocm-sdk version 2>/dev/null)"
  DL=$(dirname "$(find "$R" -name ocml.bc | head -1)"); [ -n "$DL" ] && export HIP_DEVICE_LIB_PATH=$DL
fi
export HIP_PATH=$R ROCM_PATH=$R HIP_PLATFORM=amd PATH="$R/bin:$R/lib/llvm/bin:$PATH"
say "toolchain $TOOL root $R; $($R/lib/llvm/bin/clang++ --version | head -1)"
if ! command -v cmake >/dev/null || ! command -v ninja >/dev/null; then
  python3 -m venv "$W/venv_build" && "$W/venv_build/bin/python" -m pip install -q cmake ninja >> "$LOG" 2>&1 || fail "cmake/ninja pip"
  export PATH="$W/venv_build/bin:$PATH"
fi
say "cmake $(cmake --version | head -1), ninja $(ninja --version), $(nproc) cpu"
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DGGML_OPENMP=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DCMAKE_SKIP_BUILD_RPATH=OFF \
  -DCMAKE_C_COMPILER=$R/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$R -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=OFF > "$B.cmake.log" 2>&1 || fail cmake
t1=$SECONDS
nice -n 5 cmake --build "$B" -j "$(nproc)" --target llama-server test-backend-ops > "$B.build.log" 2>&1 || fail "build rc=$?"
L=$B/bin/libggml-hip.so
[ -x "$B/bin/llama-server" ] && [ -x "$B/bin/test-backend-ops" ] && [ -s "$L" ] || fail "missing outputs: $(ls "$B/bin" | tr '\n' ' ')"
grep -a -q "GGML_CUDA_MOE_REDUCE_COL_GRID" "$L" || fail "libggml-hip.so lacks the switch string"
grep -a -q "moe_weighted_reduction_cg4_f32" "$L" || say "note: cg4 kernel symbol name not found as a plain string in libggml-hip.so"
cp "$B.cmake.log" "$B.build.log" "$O/" 2>/dev/null
python3 - "$O/build.json" "$B/bin" "$R" "$TOOL" "$((SECONDS-t0))" "$((SECONDS-t1))" <<'EOF'
import json, sys
o, b, r, t, tot, bs = sys.argv[1:]
json.dump({"bin": b, "rocm_root": r, "rocm_lib": r + "/lib", "toolchain": t, "total_s": int(tot), "build_s": int(bs)}, open(o, "w"), indent=1)
EOF
say "BUILD170_OK total $((SECONDS-t0)) s, build $((SECONDS-t1)) s, bin $(ls "$B/bin" | tr '\n' ' ')"
