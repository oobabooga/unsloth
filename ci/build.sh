#!/bin/bash
# usage: build.sh repo_url sha   (needs W, LOGS; writes $W/src/build/bin and $W/backend.env)
# One binary serves both arms: OFF and ON differ only in LLAMA_FIT_UMA_INPUT.
set -eo pipefail
. $W/venv/bin/activate
url=$1 sha=$2

if [ -x /opt/rocm/bin/hipconfig ]; then
  ROCM=$(readlink -f /opt/rocm); echo "HIP from system /opt/rocm ($ROCM)"
else
  echo "no /opt/rocm: TheRock gfx1151 SDK wheels"
  pip install -q --index-url https://repo.amd.com/rocm/whl/gfx1151/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel]" > $LOGS/rocm-pip.log 2>&1
  rocm-sdk init >> $LOGS/rocm-pip.log 2>&1
  ROCM=$(rocm-sdk path --root); echo "HIP from TheRock wheels at $ROCM"
fi
"$ROCM/bin/hipconfig" --version | tee $LOGS/hip-version.txt; echo | tee -a $LOGS/hip-version.txt

git init -q $W/src; git -C $W/src remote add origin "$url"
git -C $W/src fetch -q --depth 1 origin "$sha"; git -C $W/src checkout -q FETCH_HEAD
got=$(git -C $W/src rev-parse HEAD); echo "head $url $got" | tee -a $LOGS/shas.txt
[ "$got" = "$sha" ] || { echo "::error::checked out $got, wanted $sha"; exit 1; }

HIPCXX="$($ROCM/bin/hipconfig -l)/clang" HIP_PATH="$($ROCM/bin/hipconfig -R)" \
cmake -S $W/src -B $W/src/build -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DCMAKE_PREFIX_PATH=$ROCM \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON > $LOGS/cmake.log 2>&1 \
  || { tail -40 $LOGS/cmake.log; exit 1; }
cmake --build $W/src/build -j $(nproc) --target llama-fit-params llama-server llama-perplexity test-fit-uma > $LOGS/build.log 2>&1 \
  || { tail -60 $LOGS/build.log; exit 1; }

echo "LD_LIBRARY_PATH=$ROCM/lib:$ROCM/lib/llvm/lib:${LD_LIBRARY_PATH}" > $W/backend.env
set -a; . $W/backend.env; set +a
$W/src/build/bin/llama-server --list-devices 2>&1 | tail -3 | tee $LOGS/devices.txt
grep -q 'ROCm0' $LOGS/devices.txt || { echo "::error::no ROCm0 (would silently run on CPU)"; exit 1; }
$W/src/build/bin/test-fit-uma 2>&1 | tee $LOGS/test-fit-uma.txt
