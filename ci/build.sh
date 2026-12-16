#!/bin/bash
# usage: build.sh name sha [name sha ...]   (needs W, LOGS; writes $W/<name>/build/bin and $W/backend.env)
set -eo pipefail
. $W/venv/bin/activate

backend=""
if [ -x /opt/rocm/bin/hipconfig ]; then
  ROCM=/opt/rocm; backend=hip; echo "HIP from system /opt/rocm"
else
  echo "no /opt/rocm: trying TheRock gfx1151 SDK wheels"
  if pip install -q --index-url https://repo.amd.com/rocm/whl/gfx1151/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel]" > $LOGS/rocm-pip.log 2>&1 \
     && rocm-sdk init >> $LOGS/rocm-pip.log 2>&1; then
    ROCM=$(rocm-sdk path --root); backend=hip; echo "HIP from TheRock wheels at $ROCM"
  fi
fi
[ -n "$backend" ] && { "$ROCM/bin/hipconfig" --version || true; }

build_one() {
  local name=$1 sha=$2 be=$3
  rm -rf $W/$name/build
  [ -d $W/$name/.git ] || { git init -q $W/$name; git -C $W/$name remote add origin https://github.com/LeoBorcherding/llama.cpp.git; }
  git -C $W/$name fetch -q --depth 1 origin "$sha" && git -C $W/$name checkout -q FETCH_HEAD
  echo "$name at $(git -C $W/$name rev-parse HEAD)"
  if [ "$be" = hip ]; then
    HIPCXX="$($ROCM/bin/hipconfig -l)/clang" HIP_PATH="$($ROCM/bin/hipconfig -R)" \
    cmake -S $W/$name -B $W/$name/build -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DCMAKE_PREFIX_PATH=$ROCM \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > $LOGS/cmake-$name.log 2>&1 || return 1
  else
    cmake -S $W/$name -B $W/$name/build -G Ninja -DGGML_VULKAN=ON \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > $LOGS/cmake-$name.log 2>&1 || return 1
  fi
  cmake --build $W/$name/build -j $(nproc) --target llama-perplexity llama-server > $LOGS/build-$name.log 2>&1 || return 1
}

vulkan_sdk() {
  [ -n "$VULKAN_SDK" ] && return
  curl -fsSL -o $W/vk.tar.xz https://sdk.lunarg.com/sdk/download/latest/linux/vulkan-sdk.tar.xz
  mkdir -p $W/vksdk && tar -C $W/vksdk -xJf $W/vk.tar.xz
  export VULKAN_SDK=$(dirname $(dirname $(find $W/vksdk -path '*/x86_64/bin/glslc' | head -1)))
  export PATH=$VULKAN_SDK/bin:$PATH
}

args=("$@")
if [ "$backend" = hip ]; then
  ok=1
  for ((i=0; i<${#args[@]}; i+=2)); do
    build_one ${args[i]} ${args[i+1]} hip || { ok=0; echo "HIP build of ${args[i]} failed:"; tail -40 $LOGS/cmake-${args[i]}.log $LOGS/build-${args[i]}.log 2>/dev/null; break; }
  done
  [ $ok = 1 ] || backend=""
fi
if [ -z "$backend" ]; then
  echo "::warning::HIP unavailable or failed, falling back to Vulkan"
  vulkan_sdk; backend=vulkan
  for ((i=0; i<${#args[@]}; i+=2)); do
    build_one ${args[i]} ${args[i+1]} vulkan || { tail -60 $LOGS/build-${args[i]}.log; exit 1; }
  done
fi

if [ "$backend" = hip ]; then
  echo "BACKEND=hip" > $W/backend.env; echo "DEV=ROCm0" >> $W/backend.env
  echo "LD_LIBRARY_PATH=$ROCM/lib:$ROCM/lib/llvm/lib:${LD_LIBRARY_PATH}" >> $W/backend.env
else
  echo "BACKEND=vulkan" > $W/backend.env; echo "DEV=Vulkan0" >> $W/backend.env
  ldconfig -p | grep -q 'libvulkan.so.1 ' || echo "LD_LIBRARY_PATH=$VULKAN_SDK/lib" >> $W/backend.env
fi
cat $W/backend.env
set -a; . $W/backend.env; set +a
for ((i=0; i<${#args[@]}; i+=2)); do $W/${args[i]}/build/bin/llama-server --list-devices 2>&1 | tail -4; done
