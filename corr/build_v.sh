#!/bin/bash
# build_v.sh WORK SRC_TGZ: r14.2 source + new tests, Vulkan, base then fixed library
set -uo pipefail
W=$1; TGZ=$2; H=$(cd "$(dirname "$0")" && pwd); S=$W/src; B=$W/b; X=$W/vksdk/x86_64
mkdir -p "$S" "$W/vksdk"; tar xzf "$TGZ" -C "$S" --strip-components=1; (cd "$S" && git init -q && git apply "$H/vk_tests.patch") || exit 1
command -v cmake >/dev/null && command -v ninja >/dev/null || { python3 -m venv "$W/venv_build"; "$W/venv_build/bin/python" -m pip install -q cmake ninja; export PATH="$W/venv_build/bin:$PATH"; }
curl -fsSL --retry 4 -o "$W/vksdk.tar.xz" https://sdk.lunarg.com/sdk/download/1.4.370.0/linux/vulkansdk-linux-x86_64-1.4.370.0.tar.xz && tar xJf "$W/vksdk.tar.xz" -C "$W/vksdk" --strip-components=1 || exit 2
VL=$(ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null || ls "$X"/lib/libvulkan.so* "$X"/lib/VulkanLoader/lib/libvulkan.so* 2>/dev/null | head -1)
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_OPENMP=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR=$X/include -DVulkan_LIBRARY=$VL -DVulkan_GLSLC_EXECUTABLE=$X/bin/glslc -DCMAKE_PREFIX_PATH=$X || exit 3
cmake --build "$B" -j $(nproc) --target test-backend-ops test-fusion llama || exit 4
cp -a "$B/bin" "$W/bin_base"; echo "VL=$VL"
(cd "$S" && git apply "$H/vk_fix.patch") && cmake --build "$B" -j $(nproc) --target ggml-vulkan || exit 5
echo BUILD_V_OK
