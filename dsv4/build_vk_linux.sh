#!/bin/bash
# build_vk_linux.sh LABEL [PATCH ...]: llama.cpp (llama-server + libs) for Linux x64 Vulkan from dsv4/src_r13b_367957ab_rec.tar.xz
# (r13b sim 367957ab + reconcile_op_count rewrite), optionally with patches (applied in order with git apply). LunarG Vulkan SDK
# 1.4.357.0 tarball unpacked under $AMD_CI_WORK (no install), cmake/ninja from pip into a job venv. Output: $AMD_CI_WORK/art/LABEL/
# (llama-server + every .so of build/bin) and art/info_LABEL/.
set -u
LABEL=$1; shift
W=${AMD_CI_WORK:?}; K=${KIT_DIR:-$GITHUB_WORKSPACE/dsv4}; OUTD=$W/art/$LABEL; I=$W/art/info_$LABEL
mkdir -p "$OUTD" "$I"
log() { echo "$*" | tee -a "$I/build.txt"; }
T00=$(date +%s)
log "runner=${RUNNER_NAME:-?} label=$LABEL patches=$*"
SRC=$K/src_r13b_367957ab_rec.tar.xz
sha=$(sha256sum "$SRC" | cut -d' ' -f1); log "src sha256 $sha"
[ "$sha" = 666b66a0a3b8927177580320a2e176da475fbd504c7765986a46fb5f5705a379 ] || { log "FATAL: source tarball sha"; exit 1; }
VKV=1.4.357.0; VK=$W/vksdk
if [ ! -x "$VK/$VKV/x86_64/bin/glslc" ]; then
  mkdir -p "$VK"
  curl -fL --retry 5 -s -S -o "$W/vksdk.tar.xz" "https://sdk.lunarg.com/sdk/download/$VKV/linux/vulkan_sdk.tar.xz" || curl -fL --retry 5 -s -S -o "$W/vksdk.tar.xz" "https://sdk.lunarg.com/sdk/download/$VKV/linux/vulkansdk-linux-x86_64-$VKV.tar.xz"
  tar -xJf "$W/vksdk.tar.xz" -C "$VK" && rm -f "$W/vksdk.tar.xz"
fi
SDK=$(dirname "$(dirname "$(ls -d "$VK"/*/x86_64/bin/glslc | head -1)")")
log "vulkan sdk $SDK glslc=$([ -x "$SDK/bin/glslc" ] && echo yes)"
[ -x "$SDK/bin/glslc" ] || { log "FATAL: no glslc"; exit 1; }
VKLIB=$(ls "$SDK"/lib/VulkanLoader/lib/libvulkan.so "$SDK"/lib/libvulkan.so /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null | head -1)
log "vulkan loader lib $VKLIB"
export VULKAN_SDK=$SDK PATH=$SDK/bin:$PATH PKG_CONFIG_PATH=$SDK/lib/pkgconfig:${PKG_CONFIG_PATH:-}
python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" install -q cmake ninja > "$I/pip.log" 2>&1
export PATH=$W/bvenv/bin:$PATH
log "cmake $(cmake --version | head -1) ninja $(ninja --version) cc $(cc --version | head -1)"
S=$W/src_$LABEL; rm -rf "${S:?}"; mkdir -p "$S"; tar -xJf "$SRC" -C "$S"
for p in "$@"; do
  log "patch $p sha256 $(sha256sum "$K/$p" | cut -d' ' -f1)"
  (cd "$S" && git apply --whitespace=nowarn "$K/$p") > "$I/apply_$p.log" 2>&1 || { cat "$I/apply_$p.log" | tee -a "$I/build.txt"; log "FATAL: patch $p"; exit 2; }
done
export CCACHE_DISABLE=1
cmake -S "$S" -B "$S/build" -G Ninja -DGGML_CCACHE=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
  -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DBUILD_SHARED_LIBS=ON -DGGML_RPC=ON \
  -DLLAMA_BUILD_TESTS=$([ -n "${BUILD_TBO:-}" ] && echo ON || echo OFF) -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_NUMBER=13171 \
  "-DVulkan_LIBRARY=$VKLIB" "-DVulkan_INCLUDE_DIR=$SDK/include" -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON > "$I/configure.log" 2>&1 || { tail -40 "$I/configure.log" | tee -a "$I/build.txt"; log "FATAL: configure"; exit 3; }
TB=$(date +%s)
cmake --build "$S/build" -j "$(nproc)" -- -k 0 > "$I/build.log" 2>&1; brc=$?
log "build rc=$brc $(( $(date +%s) - TB )) s"
grep -E "FAILED:|error:" "$I/build.log" | head -30 | tee -a "$I/build.txt"
[ -x "$S/build/bin/llama-server" ] || { log "FATAL: no llama-server"; exit 4; }
cp -a "$S/build/bin/llama-server" "$OUTD/"
cp -a "$S"/build/bin/*.so* "$OUTD/" 2>/dev/null
[ -n "${BUILD_TBO:-}" ] && { cp -a "$S/build/bin/test-backend-ops" "$OUTD/" 2>/dev/null; log "test-backend-ops: $([ -x "$OUTD/test-backend-ops" ] && echo yes || echo no)"; }
ls -la "$OUTD" > "$I/pack_ls.txt"
log "version: $(LD_LIBRARY_PATH=$OUTD "$OUTD/llama-server" --version 2>&1 | tr '\n' ' ' | tail -c 400)"
log "packed $(ls "$OUTD" | wc -l) files; total $(( $(date +%s) - T00 )) s"
log "=== BUILD DONE rc=$brc ==="
