#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# ci_q51.sh WORK: Gemma-4-26B q5_1 experts, CPU only: today / raw multi-column / packed one column / packed multi-column
set -u
W=$1; K=$(cd "$(dirname "$0")" && pwd); O=$W/out; mkdir -p $O $W/m; cd $W
curl -fsSL --retry 3 -o src.tgz https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz || exit 2
echo "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2  src.tgz" | sha256sum -c --quiet - || exit 2
mkdir -p s; tar -xzf src.tgz -C s --strip-components=1; (cd s && patch -p1 -s < $K/base_792_802.patch && sha256sum -c --quiet $K/base.sha256 && patch -p1 -s < $K/r142_all.patch && patch -p1 -s < $K/q51_142.patch) || { echo "PATCH FAILED"; exit 2; }
cmake -S s -B b -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF > $O/cmake.log 2>&1 && cmake --build b -j $(nproc) --target llama-server > $O/build.log 2>&1 || { echo "BUILD FAILED"; grep -E 'error' $O/build.log | head; exit 2; }
g++ -O2 -std=c++17 -Is/ggml/include s/tests/test-cpu-repack-q51.cpp -o tq -Wl,--start-group $(find b -name 'libggml*.a') -Wl,--end-group -fopenmp -lpthread -ldl -lm || { echo "TEST LINK FAILED"; exit 2; }
get() { [ -s "$W/m/$2" ] || curl -fsSL --retry 3 -o "$W/m/$2" "https://huggingface.co/$1/resolve/main/$2"; }
G=gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf; D=mtp-gemma-4-26B-A4B-it.gguf; get unsloth/gemma-4-26B-A4B-it-GGUF $G && get unsloth/gemma-4-26B-A4B-it-GGUF $D || exit 2
curl -fsSL --retry 3 -o m/wt.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && (cd m && unzip -o -q wt.zip && cp wikitext-2-raw/wiki.test.raw .) || exit 2
(cd m && sha256sum *.gguf) | tee $O/models.sha256; sleep 30
P=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l); echo "cores $P"
bash $K/q51_job.sh $W/tq $W/b/bin $W/m/$G $W/m/$D $W/m/wiki.test.raw $O $P 4 d0,code,d2k,d16k 512; rc=$?
echo "=== JOB DONE rc $rc ==="; exit $rc
