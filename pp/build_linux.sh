#!/bin/bash
# build_linux.sh NAME PATCH ARCH TARGETS: upstream b13023 (7258196bf3d) + src/PATCH, HIP for ARCH.
# Output $AMD_CI_WORK/bins/NAME, log $AMD_CI_WORK/out/build_NAME.txt
set +e
NAME=$1; PATCH=$2; ARCH=$3; TARGETS=$4
W="$AMD_CI_WORK"; OUT="$W/out"; Q="$GITHUB_WORKSPACE/pp"
S="$W/src/$NAME"; B="$W/build/$NAME"; D="$W/bins/$NAME"
mkdir -p "$S" "$B" "$D" "$OUT"; LOG="$OUT/build_$NAME.txt"
log() { echo "$*" | tee -a "$LOG"; }
git -C "$S" init -q; git -C "$S" remote add origin https://github.com/ggml-org/llama.cpp; git -C "$S" fetch -q --depth 1 origin 7258196bf3df9cd7d78e8a00111f5412cf8c55da || { log "FATAL fetch"; exit 1; }; git -C "$S" checkout -q --detach FETCH_HEAD

export HF_UI_VERSION=b13023

git -C "$S" apply --whitespace=nowarn "$Q/src/$PATCH" || { log "FATAL patch $PATCH does not apply"; exit 1; }
log "== $NAME base upstream b13023 7258196bf3d + $PATCH sha256 $(sha256sum "$Q/src/$PATCH" | cut -c1-16) arch $ARCH runner ${RUNNER_NAME:-?}"
export HIPCXX=/opt/rocm/llvm/bin/clang HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH"
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_NATIVE=OFF -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=$ARCH -DGPU_TARGETS=$ARCH -DGGML_HIP_ROCWMMA_FATTN=OFF -DCMAKE_HIP_COMPILER="$HIPCXX" -DCMAKE_PREFIX_PATH=/opt/rocm \
  > "$OUT/cmake_$NAME.log" 2>&1 || { tail -40 "$OUT/cmake_$NAME.log"; log "FATAL configure"; exit 1; }
cmake --build "$B" --target $TARGETS -j "$(nproc)" > "$OUT/make_$NAME.log" 2>&1
brc=$?
nw=$(grep -c 'warning:' "$OUT/make_$NAME.log")
log "build rc=$brc warnings=$nw"
[ $brc = 0 ] || { grep -E "error|FAILED" "$OUT/make_$NAME.log" | head -30 | tee -a "$LOG"; exit 1; }
cp -a "$B"/bin/* "$D"/ 2>/dev/null
find "$B" -name '*.so*' \( -type f -o -type l \) -exec cp -a {} "$D"/ \;
for t in $TARGETS; do [ -x "$D/$t" ] || { log "FATAL missing $t"; exit 1; }; done
echo "--bin=$NAME=$D" >> "$W/binargs.txt"
log "BUILD_OK $NAME"
