#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# ci_job.sh WORK LEG(gemma|qwen): CPU-only op profile, server A/B, microbench (gemma leg)
set -u
W=$1; L=$2; K=$(cd "$(dirname "$0")" && pwd); O=$W/out; mkdir -p $O $W/m $W/bin; cd $W
chmod +x $K/mbs_*
curl -fsSL --retry 3 -o src.tgz https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz || exit 2
echo "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2  src.tgz" | sha256sum -c --quiet - || exit 2
mkdir -p s; tar -xzf src.tgz -C s --strip-components=1; (cd s && patch -p1 -s < $K/base_792_802.patch && sha256sum -c --quiet $K/base.sha256 && patch -p1 -s < $K/r142_all.patch) || { echo "PATCH FAILED"; exit 2; }
cmake -S s -B b -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF > $O/cmake.log 2>&1 && cmake --build b -j $(nproc) --target llama-server > $O/build.log 2>&1 || { echo "BUILD FAILED"; grep -E 'error' $O/build.log | head; exit 2; }
ln -sf $W/b/bin/llama-server $W/bin/llama-server
g++ -O1 -std=c++17 -Is/ggml/include s/tests/test-cpu-moe-one-pass.cpp -o optest -Wl,--start-group $(find b -name 'libggml*.a') -Wl,--end-group -fopenmp -lpthread -ldl -lm && GGML_CPU_MOE_ONE_PASS=trace GGML_CPU_MMID_ROWS=1 ./optest | tee $O/optest.txt | tail -3
sleep 20
P=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l); echo "cores $P"
get() { [ -s "$W/m/$2" ] || curl -fsSL --retry 3 -o "$W/m/$2" "https://huggingface.co/$1/resolve/main/$3"; }
if [ $L = gemma ]; then get unsloth/gemma-4-26B-A4B-it-GGUF g.gguf gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf || exit 2; M=$W/m/g.gguf; UB=1120
else R=unsloth/Qwen4-35B-A3B-GGUF; for i in 1 2; do f=Qwen4-35B-A3B-UD-Q4_K_XL-0000$i-of-00002.gguf; get $R $f UD-Q4_K_XL/$f || exit 2; done; M=$W/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf; UB=512; fi
A="-c 8192 --ubatch-size $UB --threads $P --gpu-layers 0 --parallel 1 --spec-type none"
export GGML_CPU_Q4K_ROUTE4=1
for a in prof profboth; do python3 -u $K/e2e.py --bin $W/bin --model $M --out $O/prof_$a --arms $a --cells d0,pp2000 --rounds 1 --cpu 1 --argv "$A"; grep -h PROF $O/prof_$a/srv_${a}_r0.log > $O/prof_$a.txt; done
python3 -u $K/e2e.py --bin $W/bin --model $M --out $O/e2e --arms base,aa,rows,one,both --cells d0,pp2000 --rounds 3 --cpu 1 --argv "$A"
[ $L = gemma ] && { bash $K/box.sh $K $O/micro "$P,$((P/2))" "avx512 avx2" 3 > $O/micro.log 2>&1; python3 $K/summ.py $O/micro/res.txt | tee $O/micro_table.txt; }
echo "=== JOB DONE ==="
