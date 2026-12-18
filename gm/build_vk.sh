#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# build_vk.sh (AMD CI, GPU masked): gm/vk_src.tar.gz (sha256 checked; upstream b13171 + the Vulkan direct512 CM1 pin) for Linux x64
# Vulkan (LunarG SDK 1.4.357.0 tarball, no install): test-backend-ops + llama-bench. Output $AMD_CI_WORK/art/vk_bins.tar.gz (pack_vk/).
set +e
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/gm"; A="$W/art"; I="$A/info"; mkdir -p "$I"
exec > >(tee -a "$I/build_vk.log") 2>&1
t0=$(date +%s)
SRC="$J/vk_src.tar.gz"; [ "$(sha256sum "$SRC" | cut -c1-64)" = "$(cat "$J/vk_src.tar.gz.sha256")" ] || { echo "FATAL: vk source sha"; exit 1; }
VKV=1.4.357.0; VK=$W/vksdk; mkdir -p "$VK"
curl -fL --retry 5 -s -S -o "$W/vksdk.tar.xz" "https://sdk.lunarg.com/sdk/download/$VKV/linux/vulkan_sdk.tar.xz" || curl -fL --retry 5 -s -S -o "$W/vksdk.tar.xz" "https://sdk.lunarg.com/sdk/download/$VKV/linux/vulkansdk-linux-x86_64-$VKV.tar.xz"
tar -xJf "$W/vksdk.tar.xz" -C "$VK" && rm -f "$W/vksdk.tar.xz"
SDK=$(dirname "$(dirname "$(ls -d "$VK"/*/x86_64/bin/glslc | head -1)")"); [ -x "$SDK/bin/glslc" ] || { echo "FATAL: no glslc"; exit 1; }
VKLIB=$(ls "$SDK"/lib/VulkanLoader/lib/libvulkan.so "$SDK"/lib/libvulkan.so /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null | head -1); echo "sdk $SDK loader $VKLIB"
export VULKAN_SDK=$SDK PATH="$W/bvenv/bin:$SDK/bin:$PATH"
[ -x "$W/bvenv/bin/ninja" ] || { python3 -m venv "$W/bvenv" && "$W/bvenv/bin/pip" -q install cmake ninja patchelf; }
mkdir -p "$W/vsrc" && tar -xzf "$SRC" -C "$W/vsrc"; S="$W/vsrc/llama.cpp"
cmake -S "$S" -B "$S/b" -G Ninja -DGGML_CCACHE=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_VULKAN=ON \
  -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF "-DVulkan_LIBRARY=$VKLIB" \
  "-DVulkan_INCLUDE_DIR=$SDK/include" -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON > "$I/cmake_vk.log" 2>&1 || { echo "FATAL: cmake"; tail -30 "$I/cmake_vk.log"; exit 2; }
grep -i coopmat "$I/cmake_vk.log" | head -4
ninja -C "$S/b" -j "$(nproc)" test-backend-ops llama-bench > "$I/ninja_vk.log" 2>&1; rc=$?; echo "vk ninja rc=$rc"; grep -E "^FAILED:|error:" "$I/ninja_vk.log" | head
[ $rc = 0 ] || exit 3
P="$W/pack_vk"; mkdir -p "$P"; ( cd "$S/b/bin" && cp -a test-backend-ops llama-bench lib*.so* "$P/" )
echo "direct512 SPIR-V in lib: $(grep -c flash_attn_f32_f16_direct512_cm1 "$P"/libggml-vulkan.so)"
tar -C "$W" -czf "$A/vk_bins.tar.gz" pack_vk && sha256sum "$A/vk_bins.tar.gz"
echo "=== VK BUILD DONE $(( $(date +%s) - t0 )) s ==="
