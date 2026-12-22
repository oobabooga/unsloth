#!/bin/bash
# final commit, upstream master a1798caa4710c4e0a59bdad63f2e8aae69e1b65f + the RMS_NORM fix: op tests with and without it, and with a lowered limit
BASE=a1798caa4710c4e0a59bdad63f2e8aae69e1b65f
J=$PWD; OUT=$J/out; mkdir -p $OUT; R=$OUT/result.txt; : > $R; say() { echo "[$SECONDS s] $*" | tee -a $R; }
(apt-get -o DPkg::Lock::Timeout=300 update -qq; apt-get -o DPkg::Lock::Timeout=300 install -y -qq mesa-vulkan-drivers vulkan-tools libvulkan1 ninja-build cmake) > $OUT/apt.log 2>&1; say "apt rc $?"
mkdir -p src vk; curl -sfL https://github.com/ggml-org/llama.cpp/archive/$BASE.tar.gz | tar xz -C src --strip-components=1
curl -sfL https://sdk.lunarg.com/sdk/download/latest/linux/vulkan-sdk.tar.xz | tar xJ -C vk --strip-components=1 || { say "SDK FAIL"; exit 3; }
VK=$J/vk/x86_64; export PATH=$VK/bin:$PATH; LIBVK=$(find $J/vk -name 'libvulkan.so*' -type f | head -1)
python3 -c "s=open('up2.patch').read(); i=s.index('diff --git a/tests/'); open('u_fix.patch','w').write(s[:i]); open('u_test.patch','w').write(s[i:])"
cd src; B=$J/build; patch -p1 < ../u_test.patch || exit 3
cmake -S . -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DGGML_BACKEND_DL=ON -DGGML_VULKAN=ON -DCMAKE_PREFIX_PATH=$VK -DVulkan_INCLUDE_DIR=$VK/include -DVulkan_LIBRARY=$LIBVK -DVulkan_GLSLC_EXECUTABLE=$VK/bin/glslc > $OUT/cmake.log 2>&1 || { tail -20 $OUT/cmake.log; exit 3; }
cmake --build $B -j $(nproc) --target test-backend-ops ggml-vulkan ggml-cpu > $OUT/build.log 2>&1; rc=$?; say "build base rc $rc"; [ $rc = 0 ] || { grep -A5 error $OUT/build.log | head -40; exit 3; }
cp -r $B/bin $J/basebin; patch -p1 < ../u_fix.patch || exit 3
cmake --build $B -j $(nproc) --target ggml-vulkan > $OUT/build2.log 2>&1; say "build fix rc $?"; cp -r $B/bin $J/fixbin
cd $J
sha256sum *bin/libggml-vulkan.so | cut -c1-90 | tee -a $R
export VK_ICD_FILENAMES=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -1) GGML_VK_VISIBLE_DEVICES=0
ops() { local b=$1 l=$2; shift 2; (cd $J/$b; env "$@" LD_LIBRARY_PATH=$J/$b timeout 2400 ./test-backend-ops test -b Vulkan0 -o RMS_NORM,RMS_NORM_MUL_ADD,RMS_NORM_MUL_ROPE,RMS_NORM_MUL_GATE,RMS_NORM_SCALE,NORM_SCALE,RMS_NORM_JOIN,ADD_RMS_NORM,ADD_RMS_NORM_MUL > $OUT/ops_$l.log 2>&1); local rc=$?
  sed -i 's/\x1b\[[0-9;]*m//g' $OUT/ops_$l.log; say "OPS $l rc $rc OK $(grep -c ': OK' $OUT/ops_$l.log) FAIL $(grep -c FAIL $OUT/ops_$l.log) | $(grep -E 'GGML_ASSERT|WGOVER|tests passed' $OUT/ops_$l.log | head -3 | cut -c1-160 | tr '\n' ' ')"; grep -E '6553[5-7]|76957' $OUT/ops_$l.log | cut -c1-150 | head -8 | tee -a $R; }
ops basebin base; ops fixbin fix
gzip -f $OUT/*.log; say DONE
