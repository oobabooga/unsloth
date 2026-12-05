#!/bin/bash
# build_cm.sh NAME SRC BACKEND [PATCH]   (Linux, GPU masked)
#   SRC  tree:<ARM>  rebuilt from public GitHub by remote_tree.py from arms.json (tree hash must MATCH)
#        mix         unslothai/llama.cpp release source b12966-mix-e49c75f (what the prebuilt was built from)
#        (fork trees are not shipped: public sources only)
#   BACKEND hip | vk ; PATCH: optional diff from cm/src applied on top
# Output: $AMD_CI_WORK/bins/NAME (llama-server + libs, RPATH $ORIGIN), $AMD_CI_WORK/out/build_NAME.txt
set +e
NAME=$1; SRC=$2; BACKEND=$3; PATCH=$4
W="$AMD_CI_WORK"; OUT="$W/out"; Q="$GITHUB_WORKSPACE/cm"
S="$W/src/$NAME"; B="$W/build/$NAME"; D="$W/bins/$NAME"
mkdir -p "$W/src" "$B" "$D" "$OUT"
LOG="$OUT/build_$NAME.txt"
log() { echo "$*" | tee -a "$LOG"; }
log "== $NAME src=$SRC backend=$BACKEND patch=${PATCH:-none} runner=${RUNNER_NAME:-?}"
case "$SRC" in
  tree:*)
    arm=${SRC#tree:}
    # reuse an earlier tree's object store (same upstream tag) to save the fetch
    if [ ! -d "$S/.git" ] && [ -d "$W/src/.gitcache/.git" ]; then mkdir -p "$S" && cp -a "$W/src/.gitcache/.git" "$S/"; fi
    python3 "$Q/remote_tree.py" "$Q/arms.json" "$arm" "$S" > "$OUT/tree_$NAME.log" 2>&1; rc=$?
    log "remote_tree $arm rc=$rc: $(tail -1 "$OUT/tree_$NAME.log")"
    [ $rc = 0 ] || { tail -20 "$OUT/tree_$NAME.log"; log "FATAL tree $arm"; exit 1; }
    [ -d "$W/src/.gitcache/.git" ] || { mkdir -p "$W/src/.gitcache" && cp -a "$S/.git" "$W/src/.gitcache/"; }
    ;;
  mix)
    mkdir -p "$S"
    [ -s "$W/mix_src.tgz" ] || curl -fL --retry 5 -s -S "https://github.com/unslothai/llama.cpp/releases/download/b12966-mix-e49c75f/llama.cpp-source-b12966-mix-e49c75f.tar.gz" -o "$W/mix_src.tgz" || { log "FATAL mix source download"; exit 1; }
    tar xzf "$W/mix_src.tgz" -C "$S" --strip-components=1 || { log "FATAL mix untar"; exit 1; }
    log "mix source sha256 $(sha256sum "$W/mix_src.tgz" | cut -c1-16)"
    ;;
  int3)
    export HF_UI_VERSION=b12973
    mkdir -p "$S"; tar xJf "$Q/src/int3.tar.xz" -C "$S" --strip-components=1 || { log "FATAL untar int3"; exit 1; }
    log "int3 tarball sha256 $(sha256sum "$Q/src/int3.tar.xz" | cut -c1-16)"
    ;;
esac
if [ -n "$PATCH" ]; then
  ( cd "$S" && { [ -d .git ] || git init -q; } && git apply --whitespace=nowarn "$Q/src/$PATCH" ) || { log "FATAL patch $PATCH does not apply"; exit 1; }
  log "applied $PATCH sha256 $(sha256sum "$Q/src/$PATCH" | cut -c1-16)"
fi
COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_NATIVE=OFF -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON)
T0=$(date +%s)
if [ "$BACKEND" = hip ]; then
  export HIPCXX=/opt/rocm/llvm/bin/clang HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH"
  cmake -S "$S" -B "$B" "${COMMON[@]}" -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=OFF \
    -DCMAKE_HIP_COMPILER="$HIPCXX" -DCMAKE_PREFIX_PATH=/opt/rocm > "$OUT/cmake_$NAME.log" 2>&1 || { tail -40 "$OUT/cmake_$NAME.log"; log "FATAL configure"; exit 1; }
else
  V="$W/vksdk"
  if [ ! -x "$V/x86_64/bin/glslc" ]; then
    mkdir -p "$V"
    curl -fL --retry 5 -s -S https://sdk.lunarg.com/sdk/download/1.4.363.1/linux/vulkansdk-linux-x86_64-1.4.363.1.tar.xz -o "$W/vksdk.tar.xz" \
      || curl -fL --retry 5 -s -S https://sdk.lunarg.com/sdk/download/latest/linux/vulkan_sdk.tar.xz -o "$W/vksdk.tar.xz"
    tar xJf "$W/vksdk.tar.xz" -C "$V" --strip-components=1 && rm -f "$W/vksdk.tar.xz"
  fi
  [ -x "$V/x86_64/bin/glslc" ] || { log "FATAL no glslc in the Vulkan SDK"; exit 1; }
  export VULKAN_SDK="$V/x86_64" PATH="$V/x86_64/bin:$PATH"
  LIBVK=$(ls "$V"/x86_64/lib/VulkanLoader/lib/libvulkan.so 2>/dev/null | head -1)
  cmake -S "$S" -B "$B" "${COMMON[@]}" -DGGML_VULKAN=ON -DVulkan_LIBRARY="$LIBVK" -DVulkan_INCLUDE_DIR="$V/x86_64/include" \
    > "$OUT/cmake_$NAME.log" 2>&1 || { tail -40 "$OUT/cmake_$NAME.log"; log "FATAL configure"; exit 1; }
fi
cmake --build "$B" --target llama-server -j "$(nproc)" > "$OUT/make_$NAME.log" 2>&1
brc=$?
if [ $brc -ne 0 ]; then grep -E "error|FAILED" "$OUT/make_$NAME.log" | head -30 | tee -a "$LOG"; log "FATAL build rc=$brc"; exit 1; fi
cp -a "$B"/bin/* "$D"/ 2>/dev/null
find "$B" -name '*.so*' \( -type f -o -type l \) -exec cp -a {} "$D"/ \;
[ -x "$D/llama-server" ] || { log "FATAL missing llama-server"; exit 1; }
log "built in $(( $(date +%s) - T0 )) s; md5 $(md5sum "$D/llama-server" | cut -c1-12)"
LD_LIBRARY_PATH="$D" "$D/llama-server" --version 2>&1 | grep -m2 -i -E 'version|built' | tee -a "$LOG"
# P3 (#479 on P1) is built right after P2 so the workflow (fingerprinted by the AMD CI queue) stays unchanged
if [ "$NAME" = P2 ] && [ "$SRC" = tree:P2 ] && [ -z "${CM_NO_P3:-}" ]; then bash "$0" P3 tree:P3 "$BACKEND"; echo "build P3 rc=$?"; fi
exit 0
