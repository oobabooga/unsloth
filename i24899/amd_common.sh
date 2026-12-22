# sourced by amd_shared.sh / amd_timing.sh: r14.2 source -> basebin, fixbin, instrbin (same tools, three libggml-vulkan.so)
set -u; H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); J=$AMD_CI_WORK; OUT=$J/out; mkdir -p $OUT; R=$OUT/result.txt; touch $R; say() { echo "[$SECONDS s] $*" | tee -a $R; }
U=https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38
get() { curl -sfL --retry 5 --retry-delay 5 --retry-all-errors "$1"; }
build_all() {
  cd $J; mkdir -p src vk venv_i; python3 -m venv venv_i >/dev/null 2>&1; PY=$J/venv_i/bin/python; $PY -m pip install -q numpy pyyaml requests tqdm ninja cmake 'huggingface_hub[hf_xet]' > $OUT/pip.log 2>&1 || say "pip rc $?"
  export PATH=$J/venv_i/bin:$PATH
  get $U/llama.cpp-source-commit-368fbb7301827e01c054f4d4613204390272a75f.tar.gz | tar xz -C src --strip-components=1 || { say "source FAIL"; exit 3; }
  get https://sdk.lunarg.com/sdk/download/latest/linux/vulkan-sdk.tar.xz | tar xJ -C vk --strip-components=1
  VK=$J/vk/x86_64; [ -x $VK/bin/glslc ] || { say "SDK FAIL"; exit 3; }; export PATH=$VK/bin:$PATH; LIBVK=$(find $J/vk -name 'libvulkan.so*' -type f | head -1)
  B=$J/build; cmake -S src -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_BACKEND_DL=ON -DGGML_VULKAN=ON -DCMAKE_PREFIX_PATH=$VK -DVulkan_INCLUDE_DIR=$VK/include -DVulkan_LIBRARY=$LIBVK -DVulkan_GLSLC_EXECUTABLE=$VK/bin/glslc > $OUT/cmake.log 2>&1 || { tail -20 $OUT/cmake.log; exit 3; }
  (cd src && patch -p1 < $H/test.patch) || exit 3
  nice cmake --build $B -j $(nproc) --target llama-bench test-backend-ops test-llama-archs ggml-vulkan ggml-cpu > $OUT/build.log 2>&1; rc=$?; say "build base rc $rc"; [ $rc = 0 ] || { grep -A5 error $OUT/build.log | head -40; exit 3; }
  cp -r $B/bin basebin; (cd src && patch -p1 < $H/fix_only.patch) || exit 3
  nice cmake --build $B -j $(nproc) --target ggml-vulkan > $OUT/build2.log 2>&1; say "build fix rc $?"; cp -r basebin fixbin; cp -L $B/bin/libggml-vulkan.so fixbin/
  (cd src && patch -p1 < $H/instr.patch) || exit 3
  nice cmake --build $B -j $(nproc) --target ggml-vulkan > $OUT/build3.log 2>&1; say "build instr rc $?"; cp -r basebin instrbin; cp -L $B/bin/libggml-vulkan.so instrbin/
  sha256sum *bin/libggml-vulkan.so | cut -c1-90 | tee -a $R; rm -rf $B
  export GGML_VK_VISIBLE_DEVICES=0; $VK/bin/vulkaninfo 2>/dev/null | grep -E 'deviceName|driverInfo|maxComputeWorkGroupCount' -A3 | grep -E 'deviceName|driverInfo|Count|=? *[0-9]{4,}' | head -14 | tee -a $R
}
