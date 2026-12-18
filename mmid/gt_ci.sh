#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# AMD CI Linux gfx1151, one job: build test-backend-ops (HIP gfx1151, TheRock clang, GGML_BACKEND_DL=OFF) from the r14g composed tree
# (pinsim 45c286558aa0 = r14f + unslothai#750, GGML_OP_COUNT reconciled with scripts/unsloth/reconcile_op_count.py --base-ref b13171,
# mmid/src_r14g.tar.xz, sha256 checked), then full `test-backend-ops -o MUL_MAT_ID` repeats: x7 default (#750 check on),
# x2 GGML_CUDA_GRAPH_SRC_TYPE_CHECK=0, and x1 on the published b13171-mix-b01aa90 rocm-gfx1151 bundle as the base control.
set +e
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/mmid"; O="$W/out"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128
mkdir -p "$O" "$RR"
t0=$(date +%s)
echo "runner ${RUNNER_NAME:-?} nproc $(nproc)"
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja > "$O/pip.log" 2>&1; export PATH="$W/bvenv/bin:$PATH"
SRC="$J/src_r14g.tar.xz"; SRC_SHA=$(cat "$J/src_r14g.sha256")
sha256sum "$SRC" | tee "$O/src_sha.txt"; grep -q "$SRC_SHA" "$O/src_sha.txt" || { echo "FATAL: source tarball sha"; exit 1; }
S="$W/src"; mkdir -p "$S" && tar -xJf "$SRC" -C "$S"
grep -c "GGML_CUDA_GRAPH_SRC_TYPE_CHECK" "$S/ggml/src/ggml-cuda/ggml-cuda.cu" | sed 's/^/#750 marker count: /' | tee "$O/tools.txt"
grep -n "GGML_OP_COUNT ==" "$S/ggml/src/ggml.c" | tee -a "$O/tools.txt"
( curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1 )
CL="$RR/llvm/bin"; [ -x "$CL/clang" ] || CL="$RR/lib/llvm/bin"
[ -x "$CL/clang" ] || { echo "FATAL: TheRock $ROCM_VER has no clang"; exit 1; }
echo "toolchain in $(( $(date +%s) - t0 )) s: $("$CL/clang" --version | head -1)" | tee -a "$O/tools.txt"
BC="$RR/lib/llvm/amdgcn/bitcode"; [ -d "$BC" ] || BC=$(dirname "$(find "$RR" -name ocml.bc | head -1)")
export HIP_PATH="$RR" ROCM_PATH="$RR" HIP_PLATFORM=amd HIP_CLANG_PATH="$CL" HIP_DEVICE_LIB_PATH="$BC" PATH="$RR/bin:$CL:$PATH" \
  LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib" LIBRARY_PATH="$RR/lib:$RR/lib64" CPATH="$RR/include"
cmake -S "$S" -B "$S/b" -G Ninja -DGGML_CCACHE=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_OPENMP=OFF -DGGML_RPC=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF \
  -DCMAKE_C_COMPILER="$CL/clang" -DCMAKE_CXX_COMPILER="$CL/clang++" -DCMAKE_CXX_FLAGS="-I$RR/include" -DGPU_TARGETS=gfx1151 \
  -DGGML_HIP=ON -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_HIP_ROCWMMA_FATTN=OFF > "$O/cmake_hip.log" 2>&1 || { echo "FATAL: cmake"; tail -40 "$O/cmake_hip.log"; exit 2; }
grep -E "^(GGML_HIP|GPU_TARGETS|GGML_HIP_GRAPHS|GGML_CUDA_GRAPHS)[:=A-Z]*" "$S/b/CMakeCache.txt" | tee -a "$O/tools.txt"
tb=$(date +%s); ninja -C "$S/b" -j "$(nproc)" test-backend-ops > "$O/ninja.log" 2>&1; rc=$?
echo "build rc=$rc in $(( $(date +%s) - tb )) s" | tee -a "$O/status.txt"; grep -E "^FAILED:|error:" "$O/ninja.log" | head -20
T="$S/b/bin/test-backend-ops"; [ -x "$T" ] || { echo "FATAL: no test-backend-ops"; exit 3; }
run() {  # run LABEL I DIR BIN ENV
  local L=$1 i=$2 D=$3 B=$4 E=$5 t=$(date +%s)
  (cd "$D" && env $E timeout 1800 "$B" test -o MUL_MAT_ID -b ROCm0 > "$O/${L}_run${i}.log" 2>&1); local rc=$?
  echo "$L run$i env=$E rc=$rc $(( $(date +%s)-t )) s; $(grep -E 'tests passed' "$O/${L}_run${i}.log" | head -1 | xargs) fails=$(grep -c 'FAIL' "$O/${L}_run${i}.log")" | tee -a "$O/status.txt"
  grep 'FAIL' "$O/${L}_run${i}.log" | sed 's/\x1b\[[0-9;]*m//g' | grep 'MUL_MAT_ID(' | head -8 | tee -a "$O/status.txt"
}
for i in 1 2 3 4 5 6 7; do run fix $i "$S/b/bin" "$T" AMD_CI_NOOP=1; done
for i in 1 2; do run kill0 $i "$S/b/bin" "$T" GGML_CUDA_GRAPH_SRC_TYPE_CHECK=0; done
# base control: the published release bundle with the CPU-only test-backend-ops built from its source (as in the r14 gate)
U=https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-b01aa90/app-b13171-mix-b01aa90-linux-x64-rocm-gfx1151.tar.gz
D="$W/a_rel"; mkdir -p "$D"; curl -sfL --retry 3 -o "$W/rel.tgz" "$U"
got=$(sha256sum < "$W/rel.tgz" | cut -c1-64); echo "rel sha $got" | tee -a "$O/status.txt"
if [ "$got" = 154b27051c365ef7e0c895ca521e528efff9d7ccbf47bd3d77d6678d4a8fcbaf ]; then
  tar xzf "$W/rel.tgz" -C "$D" && tar xzf "$J/tbo22_rel.tgz" -C "$D" && chmod +x "$D/test-backend-ops"
  unset LD_LIBRARY_PATH; run rel_base 1 "$D" "$D/test-backend-ops" AMD_CI_NOOP=1
else echo "rel sha_mismatch" | tee -a "$O/status.txt"; fi
echo "GT CI DONE in $(( $(date +%s) - t0 )) s" | tee -a "$O/status.txt"
