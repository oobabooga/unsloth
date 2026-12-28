#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# launch.sh WORK q4|g26 : published ROCm package (gfx1151) on this processor. First 20 starts of Qwen3-0.6B with 24 threads without the seven AVX-512 files and 20 with them, then launch.py.
set -u; H=$(cd "$(dirname "$0")" && pwd); mkdir -p $1/out $1/m $1/p; cd $1; W=$PWD; T=b13683-mix-c46bd51; HF=https://huggingface.co/unsloth
if [ -n "${PKG:-}" ]; then echo "package $PKG"; tar xzf $PKG -C p || exit 4; else curl -sSfL --retry 5 https://github.com/unslothai/llama.cpp/releases/download/$T/app-$T-linux-x64-rocm-gfx1151.tar.gz | tar xz -C p; fi; P=$(dirname "$(find $W/p -name llama-server | head -1)"); ldd --version | head -1; grep -m1 'model name' /proc/cpuinfo; nproc; free -m | sed -n 2p; df -h . | tail -1
get() { curl -sSfL --retry 8 -C - -o m/$(basename $2) $HF/$1/$2 || { echo "FAILED: no $2"; exit 5; }; }
cp -rs $P $W/noavx512; for f in $P/llama-server; do rm $W/noavx512/llama-server; cp $f $W/noavx512/; done   # a real file: it looks for libraries beside /proc/self/exe
for v in skylakex cannonlake cascadelake icelake cooperlake zen4 sapphirerapids; do rm $W/noavx512/libggml-cpu-$v.so; done
if [ $2 = g26 ] && [ -z "${3:-}" ]; then get Qwen3-0.6B-GGUF/resolve/main Qwen3-0.6B-UD-Q4_K_XL.gguf
for D in $W/noavx512 $P; do for i in $(seq 20); do LD_LIBRARY_PATH=$D $D/llama-server -m m/Qwen3-0.6B-UD-Q4_K_XL.gguf -ngl 0 -t 24 -c 4096 --port 18744 > s.txt 2>&1 & S=$!; for q in $(seq 300); do curl -s localhost:18744/health | grep -q ok && break; kill -0 $S 2>/dev/null || break; sleep .1; done
  l=$(grep -oE 'libggml-cpu-[a-z0-9]+' /proc/$S/maps 2>/dev/null | sort -u | tr '\n' ' '); o=$(curl -s -m 60 localhost:18744/completion -d '{"prompt":"The three states of water are","n_predict":40,"temperature":0}' | python3 -c "import json,sys; print(repr(json.load(sys.stdin)['content'][:70]))" 2>/dev/null); kill $S 2>/dev/null; wait $S 2>/dev/null; r=$?; echo "SMALL $(basename $D) $l ${o:-NO REPLY, rc $r}"; done; done 2>/dev/null | sed "s|SMALL $(basename $P) |SMALL published |" | sort | uniq -c; fi
if [ $2 = q4 ]; then R=Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad; for i in 1 2; do get $R UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000$i-of-00002.gguf; done; get $R mmproj-BF16.gguf; L="q4v16 q4v12"
elif [ $2 = ink ]; then R=Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1; for f in Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-BF16.gguf; do get $R $f; done; L="i16 i12"
else R=gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841; for f in gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf mtp-gemma-4-26B-A4B-it.gguf mmproj-BF16.gguf; do get $R $f; done; L="g16 g12"; fi; ls -la m
python3 -u $H/launch.py $P m $H/plans.json ${3:-$L}; r=$?; rm -rf m p noavx512 slots; echo "ALL DONE rc $r"
