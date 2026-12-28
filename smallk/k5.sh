#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# k5.sh WORK MODELDIR : gfx1151, published package only: why is the processor's product wrong in the operator test beside ROCm in WSL2, and are replies with layers on the processor right?
set -u; H=$(cd "$(dirname "$0")" && pwd); B=$1; M=$2; mkdir -p $B/out; cd $B || exit 1; exec > >(tee out/run.log) 2>&1; export HSA_ENABLE_DXG_DETECTION=1 ROCR_VISIBLE_DEVICES=0; X=${LDX:-}
die() { echo "STOP: $*"; exit 1; }
A=app-b13683-mix-c46bd51-linux-x64-rocm-gfx1151.tar.gz; U=https://github.com/unslothai/llama.cpp/releases/download/b13683-mix-c46bd51; curl -sSfL --retry 5 -o $A $U/$A; [ "$(sha256sum $A | cut -d' ' -f1)" = 7dee1ab466c406029d9b6150062aeb029f8c010a0a8010f81e8704b889398cee ] || die package
mkdir x && tar xzf $A -C x && rm $A; mv "$(dirname "$(find x -name llama-server -type f | head -1)")" p; D=$B/p; export LD_LIBRARY_PATH=${X:+$X:}$D
if command -v g++ > /dev/null; then CXX=g++; else python3 -m venv v && v/bin/pip -q install ziglang || die compiler; CXX="$B/v/bin/python -m ziglang c++"; fi; echo "compiler $CXX"; grep -m1 'model name' /proc/cpuinfo; nproc; uname -r; free -m | sed -n 2p
mkdir w; (cd w && curl -sSfL --retry 5 $U/llama.cpp-source-b13683-mix-c46bd51.tar.gz | tar xz --strip-components=1) || die source
python3 $H/patch_probe.py w/tests/test-backend-ops/common.cpp || die patch
(cd w && for f in tests/test-backend-ops/*.cpp; do echo $f; done | xargs -P 8 -I{} sh -c "$CXX -std=c++17 -O1 -w -DGGML_BACKEND_DL -Iggml/include -Iggml/src -Itests -Itests/test-backend-ops -c {} -o {}.o" && $CXX -o $D/test-backend-ops tests/test-backend-ops/*.o $(ls $D/libggml.so* | head -1) $(ls $D/libggml-base.so* | head -1) -lpthread -ldl -Wl,--allow-shlib-undefined) || die "test program not built"
F='^type_a=f32,type_b=f32,m=(1|3|16),n=(1|7|3072),k=1,'
ops() { local n=0 bad=0 none=0 i; for i in $(seq ${N:-10}); do env "$@" timeout 120 $D/test-backend-ops test -b ROCm0 -o MUL_MAT -p "$F" > one.txt 2>&1; n=$((n+1)); if grep -aqE 'PROBE (right|50).*wrong [1-9]|ERR =' one.txt; then bad=$((bad+1)); [ $bad -le 2 ] && grep -aE 'PROBE|ERR|loaded CPU' one.txt | grep -a -B2 -A3 -E 'wrong [1-9]|ERR' | cut -c1-900; elif ! grep -qaE '([0-9]+)/\1 tests passed' one.txt; then none=$((none+1)); [ $none = 1 ] && tail -4 one.txt | cut -c1-300; fi; done; echo "OPS $* wrong in $bad of $n, no answer in $none"; }
ops A=0; for m in 0 1 2 3 4 5 6 7 8; do ops PROBE=$m; done; ops PROBE=0 HSA_ENABLE_SDMA=0; ops PROBE=0 GPU_MAX_HW_QUEUES=1; ops PROBE=0 OMP_WAIT_POLICY=active; ops PROBE=0 GLIBC_TUNABLES=glibc.malloc.hugetlb=0 MALLOC_PERTURB_=165
HIP=$(ls ${X:-$D}/libamdhip64.so.7 | head -1); $CXX -std=c++17 -O2 -mavx512f -o zmm $H/zmm.cpp -ldl -lpthread && { ./zmm - 20; ./zmm $HIP 60; HSA_ENABLE_SDMA=0 ./zmm $HIP 30; }
echo "PROBES DONE"
if [ -d "$M" ]; then R="python3 -u $H/real2.py $D"; unset LD_LIBRARY_PATH
$R $M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf q4cpu $B/out ${ARMS:-on,off,on} $H/text.txt -ngl 999 --fit off --n-cpu-moe 6
$R $M/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf g26cpu $B/out ${ARMS:-on,off,on} $H/text.txt -ngl 24 --fit off; fi
rm -rf p v w x zmm out/slots; echo "ALL DONE"
