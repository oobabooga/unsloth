#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Builds the public llama.cpp fork once for gfx1151 with TheRock's compiler, then four ROCm libraries from it: base (parent of the pull request),
# old = #1107, b4096 = the pull request, b8192 / b2048 = the same with other block lengths; all with a launch log and a switch that forces the tile kernel (grpcases.py)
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
cmake -S "$S" -B "$S/build" -G Ninja -DGGML_CCACHE=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_RPATH=ON \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
  -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" -DCMAKE_CXX_FLAGS="-I$RR/include" -DGPU_TARGETS=gfx1151 \
  -DGGML_HIP=ON -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_HIP_ROCWMMA_FATTN=OFF > "$I/cmake.log" 2>&1 || { echo "FATAL: cmake"; tail -40 "$I/cmake.log"; exit 2; }
arm() { # NAME TARGETS..
  local n=$1; shift; ninja -C "$S/build" -j "$(nproc)" "$@" > "$I/ninja_$n.log" 2>&1; local rc=$?; echo "$n ninja rc=$rc after $(( $(date +%s) - t0 )) s, compiled $(grep -c 'Building HIP' "$I/ninja_$n.log") HIP files"
  [ $rc = 0 ] || { grep -E "^FAILED:|error:" "$I/ninja_$n.log" | head; exit 3; }
  mkdir -p "$W/bins/$n"; cp -P "$S"/build/bin/libggml-hip.so* "$W/bins/$n/"; }
cells() { sed -i -E "s/^#define GGML_FA_VKQ_LOOP_CELLS [0-9]+/#define GGML_FA_VKQ_LOOP_CELLS $1/" "$S/ggml/src/ggml-cuda/fattn-mma-f16.cuh"; [ "$(grep -c "^#define GGML_FA_VKQ_LOOP_CELLS $1$" "$S/ggml/src/ggml-cuda/fattn-mma-f16.cuh")" = 1 ] || { echo "FATAL: cells"; exit 3; }; }
arm b4096 test-backend-ops llama-bench; cells 8192; arm b8192 ggml-hip; cells 2048; arm b2048 ggml-hip; ( cd "$S" && git checkout -q $P -- ggml/src/ggml-cuda/fattn-mma-f16.cuh ); arm old ggml-hip
mkdir -p "$W/bins/common"; cp -P "$S"/build/bin/*.so* "$S/build/bin/test-backend-ops" "$S/build/bin/llama-bench" "$W/bins/common/"; rm -f "$W"/bins/common/libggml-hip.so*
"$CL/clang++" -O2 -std=c++17 -I"$S/ggml/include" "$J/known.cpp" -L"$S/build/bin" -lggml -lggml-base -lpthread -Wl,--allow-shlib-undefined -o "$W/bins/common/known" || { echo "FATAL: known"; exit 3; }
"$CL/clang++" -O2 -std=c++17 -I"$S/include" -I"$S/ggml/include" "$J/fakld.cpp" -L"$S/build/bin" -lllama -lggml -lggml-base -lpthread -Wl,--allow-shlib-undefined -o "$W/bins/common/fakld" || { echo "FATAL: fakld"; exit 3; }
"$W/bvenv/bin/pip" -q install pyarrow huggingface_hub >> "$I/pip.log" 2>&1; mkdir -p "$W/bins/texts"; HF_HOME="$W/hf" "$W/bvenv/bin/python" - "$W/bins/texts" "$S" <<'P' || { echo "FATAL: texts"; exit 3; }
import glob, os, random, sys
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download as h
o, S = sys.argv[1:]; w = "".join(x for n in ("validation", "test") for x in pq.read_table(h("Salesforce/wikitext", "wikitext-103-raw-v1/%s-00000-of-00001.parquet" % n, repo_type="dataset"))["text"].to_pylist())
open(o + "/wiki.txt", "w", encoding="utf-8").write(w[:900000]); s = sorted(glob.glob(S + "/src/**/*.cpp", recursive=True) + glob.glob(S + "/common/*.cpp") + glob.glob(S + "/tools/server/*.cpp")); random.Random(3).shuffle(s)
open(o + "/code.txt", "w", encoding="utf-8").write("".join("// %s\n" % os.path.basename(x) + open(x, encoding="utf-8", errors="replace").read() for x in s)[:900000])
P
sha256sum "$W"/bins/*/* | tee "$I/bin_sha.txt"; [ "$(sha256sum "$W"/bins/{old,b2048,b4096,b8192}/libggml-hip.so | awk '{print $1}' | sort -u | wc -l)" = 4 ] || { echo "FATAL: libraries are not four different ones"; exit 3; }
tar -C "$W/bins" -czf "$A/at_bins.tar.gz" common b4096 b8192 b2048 old texts && echo "=== BUILD DONE $(( $(date +%s) - t0 )) s ==="
