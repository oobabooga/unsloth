#!/bin/bash
# build_linux.sh NAME SRC BACKEND TARGETS [PATCH] [EXTRA_CMAKE]
#   EXTRA_CMAKE optional extra cmake -D flags (the one flag under test)
#   SRC     up:<sha>  ggml-org/llama.cpp at that commit (shallow fetch)
#           mix       unslothai/llama.cpp release source of b12966-mix-e49c75f (what the prebuilt was built from)
#           tar:<f>   a source tarball shipped in this branch (q4amd/src/*.tar.xz)
#   BACKEND hip | vk
#   PATCH   optional diff applied on top (git apply)
# Output: $AMD_CI_WORK/bins/NAME/ (executables + shared libs, RPATH $ORIGIN) and $AMD_CI_WORK/out/build_NAME.txt
set +e
NAME=$1; SRC=$2;
case $1 in gfx120x) GFX="gfx1200;gfx1201";; gfx*) GFX=$1;; *) GFX=gfx1151;; esac
 BACKEND=$3; TARGETS=$4; PATCH=$5; EXTRA=$6
W="$AMD_CI_WORK"; OUT="$W/out"; Q="$GITHUB_WORKSPACE/q4amd"
S="$W/src/$NAME"; B="$W/build/$NAME"; D="$W/bins/$NAME"
mkdir -p "$S" "$B" "$D" "$OUT"
LOG="$OUT/build_$NAME.txt"
log() { echo "$*" | tee -a "$LOG"; }
log "== $NAME src=$SRC backend=$BACKEND targets=$TARGETS patch=${PATCH:-none} extra=${EXTRA:-none} runner=${RUNNER_NAME:-?}"
case "$SRC" in
  up:*)
    sha=${SRC#up:}
    git -C "$S" init -q; git -C "$S" remote add origin https://github.com/ggml-org/llama.cpp
    git -C "$S" fetch -q --depth 1 origin "$sha" || { log "FATAL fetch $sha"; exit 1; }
    git -C "$S" checkout -q --detach FETCH_HEAD
    log "checked out $(git -C "$S" rev-parse HEAD)"
    ;;
  mix)
    curl -fL --retry 5 -s -S "https://github.com/unslothai/llama.cpp/releases/download/b12966-mix-e49c75f/llama.cpp-source-b12966-mix-e49c75f.tar.gz" -o "$W/mix_src.tgz" || { log "FATAL mix source download"; exit 1; }
    tar xzf "$W/mix_src.tgz" -C "$S" --strip-components=1 || { log "FATAL mix untar"; exit 1; }
    log "mix source sha256 $(sha256sum "$W/mix_src.tgz" | cut -c1-16)"
    ;;
  tar:*)
    # no git metadata in the tarball, so the build number is 0 and the UI assets would be fetched as version b0
    export HF_UI_VERSION=b12973
    f="$Q/src/${SRC#tar:}"
    tar xJf "$f" -C "$S" || { log "FATAL untar $f"; exit 1; }
    log "source tarball $f sha256 $(sha256sum "$f" | cut -c1-16)"
    ;;
esac
if [ -n "$PATCH" ] && [ "$PATCH" != "-" ]; then
  ( cd "$S" && git init -q 2>/dev/null; git -C "$S" apply --whitespace=nowarn "$Q/src/$PATCH" ) || { log "FATAL patch $PATCH does not apply"; exit 1; }
  log "applied $PATCH sha256 $(sha256sum "$Q/src/$PATCH" | cut -c1-16)"
fi
COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
        -DGGML_NATIVE=OFF -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON)
T0=$(date +%s)
if [ "$BACKEND" = hip ]; then
  export HIPCXX=/opt/rocm/llvm/bin/clang HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH"
  cmake -S "$S" -B "$B" "${COMMON[@]}" -DGGML_HIP=ON "-DAMDGPU_TARGETS=$GFX" "-DGPU_TARGETS=$GFX" -DGGML_HIP_ROCWMMA_FATTN=OFF \
    -DCMAKE_HIP_COMPILER="$HIPCXX" -DCMAKE_PREFIX_PATH=/opt/rocm $EXTRA > "$OUT/cmake_$NAME.log" 2>&1 || { tail -40 "$OUT/cmake_$NAME.log"; log "FATAL configure"; exit 1; }
else
  V="$W/vksdk"
  if [ ! -x "$V/x86_64/bin/glslc" ]; then
    mkdir -p "$V"
    curl -fL --retry 5 -s -S https://sdk.lunarg.com/sdk/download/1.4.363.1/linux/vulkansdk-linux-x86_64-1.4.363.1.tar.xz -o "$W/vksdk.tar.xz" \
      || curl -fL --retry 5 -s -S https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz -o "$W/vksdk.tar.xz"
    tar xJf "$W/vksdk.tar.xz" -C "$V" --strip-components=1 && rm -f "$W/vksdk.tar.xz"
  fi
  [ -x "$V/x86_64/bin/glslc" ] || { log "FATAL no glslc in the Vulkan SDK"; ls "$V" "$V"/* | head -20 | tee -a "$LOG"; exit 1; }
  export VULKAN_SDK="$V/x86_64" PATH="$V/x86_64/bin:$PATH"
  LIBVK=$(ls "$V"/x86_64/lib/VulkanLoader/lib/libvulkan.so 2>/dev/null | head -1)
  cmake -S "$S" -B "$B" "${COMMON[@]}" -DGGML_VULKAN=ON -DVulkan_LIBRARY="$LIBVK" -DVulkan_INCLUDE_DIR="$V/x86_64/include" \
    > "$OUT/cmake_$NAME.log" 2>&1 || { tail -40 "$OUT/cmake_$NAME.log"; log "FATAL configure"; exit 1; }
fi
cmake --build "$B" --target $TARGETS -j "$(nproc)" > "$OUT/make_$NAME.log" 2>&1
brc=$?
if [ $brc -ne 0 ]; then grep -E "error|FAILED" "$OUT/make_$NAME.log" | head -30 | tee -a "$LOG"; log "FATAL build rc=$brc"; exit 1; fi
cp -a "$B"/bin/* "$D"/ 2>/dev/null
find "$B" -name '*.so*' \( -type f -o -type l \) -exec cp -a {} "$D"/ \;
grep -E 'GGML_HIP_MMVQ_VDR4|GGML_HIP_GRAPHS|GGML_HIP_NO_VMM' "$B/CMakeCache.txt" | tee -a "$LOG"
log "built in $(( $(date +%s) - T0 )) s: $(ls "$D" | tr '\n' ' ')"
for t in $TARGETS; do [ -x "$D/$t" ] || { log "FATAL missing $t"; exit 1; }; done
# hard asserts (linux_prep.sh refuses any built bin dir without BUILD_OK): the patch is in the tree, and the flag under test reached
# the HIP compile lines exactly as requested (ON: every ggml-hip compile carries -DGGML_HIP_MMVQ_VDR4; OFF: none does)
if [ -n "$PATCH" ] && [ "$PATCH" != "-" ]; then
  n_src=$(grep -c 'GGML_CUDA_MMVQ_KQ_VDR4' "$S/ggml/src/ggml-cuda/vecdotq.cuh" "$S/ggml/src/ggml-cuda/mmvq.cu" | awk -F: '{s+=$2} END {print s}')
  [ "${n_src:-0}" -ge 4 ] || { log "FATAL patched source markers missing ($n_src)"; exit 1; }
fi
n_def=$(grep -c -- '-DGGML_HIP_MMVQ_VDR4' "$B/build.ninja")
case "$EXTRA" in
  *GGML_HIP_MMVQ_VDR4=ON*)  [ "$n_def" -gt 0 ] || { log "FATAL VDR4=ON requested but no compile line defines it"; exit 1; } ;;
  *GGML_HIP_MMVQ_VDR4=OFF*) [ "$n_def" = 0 ] || { log "FATAL VDR4=OFF requested but $n_def compile lines define it"; exit 1; } ;;
esac
grep -q "GGML_HIP_MMVQ_VDR4:BOOL=$(echo "$EXTRA" | sed -n 's/.*GGML_HIP_MMVQ_VDR4=\(ON\|OFF\).*/\1/p')" "$B/CMakeCache.txt" || [ -z "$EXTRA" ] || { log "FATAL CMakeCache VDR4 value mismatch"; exit 1; }
grep -h "GGML_HIP_MMVQ_VDR4" "$OUT/cmake_$NAME.log" | tee -a "$LOG"
case "$GFX" in gfx120*) want=ON;; *) want=OFF;; esac
grep -q "GGML_HIP_MMVQ_VDR4:BOOL=$want" "$B/CMakeCache.txt" || { log "FATAL default VDR4 for $GFX is not $want"; exit 1; }
if [ $want = ON ]; then [ "$n_def" -gt 0 ] || { log "FATAL ON but no defines"; exit 1; }; else [ "$n_def" = 0 ] || { log "FATAL OFF but defines"; exit 1; }; fi
log "default check ok: $GFX -> $want, defines $n_def"
log "asserts ok: patch markers ${n_src:-n/a}, VDR4 compile defines $n_def"
echo "src=$SRC patch=${PATCH:-none} extra=$EXTRA vdr4_defines=$n_def" > "$D/BUILD_OK"
LD_LIBRARY_PATH="$D" ldd "$D/llama-bench" | grep -E 'not found|ggml|vulkan|amdhip' | tee -a "$LOG"
exit 0
