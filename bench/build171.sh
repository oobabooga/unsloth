#!/bin/bash
# build171.sh WORK SRC_TGZ BACKEND(vk|hip): o1 r171 build on the AMD CI gfx1151 runner (or a DEGIMA pod).
# Public r14.2 release source llama.cpp-source-b13171-mix-036ab38.tar.gz (sha256 checked by the caller) + g15 r32 32a (Vulkan
# GGML_VK_MOE_GATE_UP_Q8) + 32b (HIP GGML_HIP_HC_MIX2_DOWN_R) + o1r171 test-backend-ops cases. One binary per backend serves
# every arm (switch unset = stock code path). Targets llama-server, llama-perplexity, test-backend-ops, plus moe_q8_bitid (vk).
# vk:  system glslc if it has GL_EXT_integer_dot_product support, else the LunarG SDK 1.4.370.0 tarball (public) under WORK.
# hip: /opt/rocm when it has clang++ + hip/hipblas cmake configs, else TheRock ROCm wheels (repo.amd.com gfx index).
# GFX (env, default gfx1151) = the HIP target. Writes $WORK/out/build_<be>.json, prints BUILD171_OK / BUILD171_FAIL.
set -uo pipefail
W=$1; TGZ=$2; BE=$3; H=$(cd "$(dirname "$0")" && pwd); O=$W/out; S=$W/src171_$BE; B=$W/build171_$BE
GFX=${GFX:-gfx1151}; VKSDK_VER=${VKSDK_VER:-1.4.370.0}
mkdir -p "$O"; LOG=$O/build171_$BE.log; : > "$LOG"
say() { echo "$(date +%H:%M:%S) [$BE] $*" | tee -a "$LOG"; }
fail() { say "BUILD171_FAIL: $*"; for f in "$B.cmake.log" "$B.build.log"; do [ -s "$f" ] && { echo "== tail $f"; tail -n 80 "$f"; } | tee -a "$LOG"; done; exit 1; }
t0=$SECONDS
rm -rf "$S" && mkdir -p "$S" && tar xzf "$TGZ" -C "$S" --strip-components=1 || fail untar
for p in 32a-vk-moe-gate-up-q8-1 32b-hip-hc-mix2-down-unroll o1r171-tbo-cases; do
  (cd "$S" && patch -p1 --forward -s < "$H/$p.patch") || fail "patch $p"
  say "patch $p sha256 $(sha256sum "$H/$p.patch" | cut -c1-64)"
done
grep -q GGML_VK_MOE_GATE_UP_Q8 "$S/ggml/src/ggml-vulkan/ggml-vulkan.cpp" || fail "32a switch missing"
grep -q GGML_HIP_HC_MIX2_DOWN_R "$S/ggml/src/ggml-cuda/hc-mix2.cu" || fail "32b switch missing"
grep -q o1r171 "$S/tests/test-backend-ops.cpp" || fail "o1r171 test cases missing"
if ! command -v cmake >/dev/null || ! command -v ninja >/dev/null; then
  python3 -m venv "$W/venv_build" && "$W/venv_build/bin/python" -m pip install -q cmake ninja >> "$LOG" 2>&1 || fail "cmake/ninja pip"
  export PATH="$W/venv_build/bin:$PATH"
fi
COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON
  -DGGML_OPENMP=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DCMAKE_SKIP_BUILD_RPATH=OFF)
TGT=(llama-server llama-perplexity test-backend-ops)
TOOL=""; LIBDIR=""
if [ "$BE" = vk ]; then
  GL=$(command -v glslc || true)
  if [ -n "$GL" ] && printf '#version 450\n#extension GL_EXT_integer_dot_product : require\nvoid main(){}\n' > "$W/idot.comp" && "$GL" -fshader-stage=compute --target-env=vulkan1.3 "$W/idot.comp" -o "$W/idot.spv" >> "$LOG" 2>&1 && [ -e /usr/include/vulkan/vulkan.hpp ]; then
    TOOL="system_glslc $($GL --version 2>&1 | head -1)"; VKX=()
  else
    X=$W/vksdk/x86_64
    if [ ! -x "$X/bin/glslc" ]; then
      mkdir -p "$W/vksdk"; curl -fsSL --retry 4 -o "$W/vksdk.tar.xz" "https://sdk.lunarg.com/sdk/download/$VKSDK_VER/linux/vulkansdk-linux-x86_64-$VKSDK_VER.tar.xz" || fail "vksdk download"
      say "vksdk sha256 $(sha256sum "$W/vksdk.tar.xz" | cut -c1-64)"
      tar xJf "$W/vksdk.tar.xz" -C "$W/vksdk" --strip-components=1 || fail "vksdk untar"; rm -f "$W/vksdk.tar.xz"
    fi
    [ -x "$X/bin/glslc" ] || fail "no glslc in the SDK"
    export VULKAN_SDK=$X PATH="$X/bin:$PATH"; TOOL="lunarg_$VKSDK_VER"
    VL=$(ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null || ls "$X"/lib/libvulkan.so* "$X"/lib/VulkanLoader/lib/libvulkan.so* 2>/dev/null | head -1)
    VKX=(-DVulkan_INCLUDE_DIR=$X/include -DVulkan_LIBRARY=$VL -DVulkan_GLSLC_EXECUTABLE=$X/bin/glslc)
  fi
  say "toolchain $TOOL"
  cmake -S "$S" -B "$B" "${COMMON[@]}" -DGGML_VULKAN=ON "${VKX[@]}" > "$B.cmake.log" 2>&1 || fail cmake
  grep -q "GL_EXT_integer_dot_product supported" "$B.cmake.log" || fail "glslc lacks GL_EXT_integer_dot_product (32a needs it)"
  L=$B/bin/libggml-vulkan.so; SW=GGML_VK_MOE_GATE_UP_Q8
else
  if [ -x /opt/rocm/lib/llvm/bin/clang++ ] && ls /opt/rocm/lib/cmake/hip/hip-config.cmake /opt/rocm/lib/cmake/hipblas/hipblas-config.cmake >/dev/null 2>&1; then
    R=/opt/rocm; TOOL=opt_rocm
  else
    say "no usable /opt/rocm dev toolchain; TheRock wheels for $GFX"
    python3 -m venv "$W/venv_rocm" || fail "venv_rocm"
    "$W/venv_rocm/bin/python" -m pip install -q --upgrade pip >> "$LOG" 2>&1
    IDX=https://repo.amd.com/rocm/whl/$GFX/
    "$W/venv_rocm/bin/python" -m pip install -q --index-url "$IDX" "rocm[libraries,devel]" >> "$LOG" 2>&1 || fail "rocm pip ($IDX)"
    export PATH="$W/venv_rocm/bin:$PATH"
    rocm-sdk init >> "$LOG" 2>&1 || true
    R=$(rocm-sdk path --root) || fail "rocm-sdk path"; TOOL="therock_$(rocm-sdk version 2>/dev/null)"
    DL=$(dirname "$(find "$R" -name ocml.bc | head -1)"); [ -n "$DL" ] && export HIP_DEVICE_LIB_PATH=$DL
  fi
  export HIP_PATH=$R ROCM_PATH=$R HIP_PLATFORM=amd PATH="$R/bin:$R/lib/llvm/bin:$PATH"
  say "toolchain $TOOL root $R; $($R/lib/llvm/bin/clang++ --version | head -1)"
  cmake -S "$S" -B "$B" "${COMMON[@]}" -DCMAKE_C_COMPILER=$R/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER=$R/lib/llvm/bin/clang++ \
    -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$R -DGGML_HIP=ON -DGPU_TARGETS=$GFX -DGGML_HIP_ROCWMMA_FATTN=OFF > "$B.cmake.log" 2>&1 || fail cmake
  L=$B/bin/libggml-hip.so; SW=GGML_HIP_HC_MIX2_DOWN_R; LIBDIR=$R/lib
fi
say "cmake $(cmake --version | head -1), ninja $(ninja --version), $(nproc) cpu"
t1=$SECONDS
nice -n 5 cmake --build "$B" -j "${NJ:-$(nproc)}" --target "${TGT[@]}" > "$B.build.log" 2>&1 || fail "build rc=$?"
for x in llama-server llama-perplexity test-backend-ops; do [ -x "$B/bin/$x" ] || fail "missing $x"; done
[ -s "$L" ] || fail "missing $L"
grep -a -q "$SW" "$L" || fail "$L lacks the switch string $SW"
if [ "$BE" = vk ]; then
  g++ -O2 -std=c++17 "$H/moe_q8_bitid.cpp" -I"$S/ggml/include" -L"$B/bin" -lggml -lggml-base '-Wl,-rpath,$ORIGIN' -o "$B/bin/moe_q8_bitid" >> "$LOG" 2>&1 || fail "moe_q8_bitid"
fi
cp "$B.cmake.log" "$B.build.log" "$O/" 2>/dev/null
python3 - "$O/build_$BE.json" "$B/bin" "$LIBDIR" "$TOOL" "$((SECONDS-t0))" "$((SECONDS-t1))" <<'EOF'
import json, sys
o, b, l, t, tot, bs = sys.argv[1:]
json.dump({"bin": b, "lib": l, "toolchain": t, "total_s": int(tot), "build_s": int(bs)}, open(o, "w"), indent=1)
EOF
say "BUILD171_OK total $((SECONDS-t0)) s, build $((SECONDS-t1)) s"
