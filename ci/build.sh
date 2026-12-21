#!/bin/bash
# usage: build.sh name repo_url sha [name repo_url sha ...]   (needs W, LOGS; writes $W/<name>/build/bin and $W/backend.env)
# HIP only: the question is about the ROCm backend, so no Vulkan fallback.
set -eo pipefail
. $W/venv/bin/activate

if [ -x /opt/rocm/bin/hipconfig ]; then
  ROCM=$(readlink -f /opt/rocm); echo "HIP from system /opt/rocm ($ROCM)"
else
  echo "no /opt/rocm: TheRock gfx1151 SDK wheels"
  pip install -q --index-url https://repo.amd.com/rocm/whl/gfx1151/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel]" > $LOGS/rocm-pip.log 2>&1
  rocm-sdk init >> $LOGS/rocm-pip.log 2>&1
  ROCM=$(rocm-sdk path --root); echo "HIP from TheRock wheels at $ROCM"
fi
"$ROCM/bin/hipconfig" --version | tee $LOGS/hip-version.txt; echo | tee -a $LOGS/hip-version.txt

args=("$@")
for ((i=0; i<${#args[@]}; i+=3)); do
  name=${args[i]} url=${args[i+1]} sha=${args[i+2]}
  git init -q $W/$name; git -C $W/$name remote add origin "$url"
  git -C $W/$name fetch -q --depth 1 origin "$sha"; git -C $W/$name checkout -q FETCH_HEAD
  got=$(git -C $W/$name rev-parse HEAD); echo "$name $url $got" | tee -a $LOGS/shas.txt
  [ "$got" = "$sha" ] || { echo "::error::$name checked out $got, wanted $sha"; exit 1; }
  HIPCXX="$($ROCM/bin/hipconfig -l)/clang" HIP_PATH="$($ROCM/bin/hipconfig -R)" \
  cmake -S $W/$name -B $W/$name/build -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DCMAKE_PREFIX_PATH=$ROCM \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > $LOGS/cmake-$name.log 2>&1 \
    || { tail -40 $LOGS/cmake-$name.log; exit 1; }
  cmake --build $W/$name/build -j $(nproc) --target llama-perplexity llama-server > $LOGS/build-$name.log 2>&1 \
    || { tail -60 $LOGS/build-$name.log; exit 1; }
done

{ echo "LD_LIBRARY_PATH=$ROCM/lib:$ROCM/lib/llvm/lib:${LD_LIBRARY_PATH}"; } > $W/backend.env
set -a; . $W/backend.env; set +a
for ((i=0; i<${#args[@]}; i+=3)); do
  $W/${args[i]}/build/bin/llama-server --list-devices 2>&1 | tail -3 | tee $LOGS/devices-${args[i]}.txt
  grep -q 'ROCm0' $LOGS/devices-${args[i]}.txt || { echo "::error::${args[i]} sees no ROCm0 (would silently run on CPU)"; exit 1; }
done
