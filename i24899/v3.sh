#!/bin/bash
# final pin on b13559 (public upstream source + pin3.patch): op tests and restores on gfx1151 and lavapipe, which rms_norm.comp variant runs at which x limit
H=$(cd "$(dirname "$0")" && pwd); J=$AMD_CI_WORK; OUT=$J/out; mkdir -p $OUT; R=$OUT/result.txt; : > $R; say() { echo "[$SECONDS s] $*" | tee -a $R; }; cd $J
python3 -m venv venv_i >/dev/null 2>&1; PY=$J/venv_i/bin/python; $PY -m pip install -q numpy pyyaml requests tqdm ninja cmake > $OUT/pip.log 2>&1; export PATH=$J/venv_i/bin:$PATH
get() { curl -sfL --retry 5 --retry-delay 5 --retry-all-errors "$1"; }; mkdir -p src vk
get https://github.com/ggml-org/llama.cpp/archive/6a72ead8115d17ffe8d37bd32d49cd1135548f96.tar.gz | tar xz -C src --strip-components=1 || { say "source FAIL"; exit 3; }
get https://sdk.lunarg.com/sdk/download/latest/linux/vulkan-sdk.tar.xz | tar xJ -C vk --strip-components=1; VK=$J/vk/x86_64; export PATH=$VK/bin:$PATH; LIBVK=$(find $J/vk -name 'libvulkan.so*' -type f | head -1); B=$J/build
python3 -c "s=open('$H/pin3.patch').read(); i=s.index('diff --git a/tests/'); open('fix.patch','w').write(s[:i]); open('test.patch','w').write(s[i:])"
patch -d src -p1 < test.patch || exit 3
cmake -S src -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DGGML_BACKEND_DL=ON -DGGML_VULKAN=ON -DCMAKE_PREFIX_PATH=$VK -DVulkan_INCLUDE_DIR=$VK/include -DVulkan_LIBRARY=$LIBVK -DVulkan_GLSLC_EXECUTABLE=$VK/bin/glslc > $OUT/cmake.log 2>&1 || { tail -20 $OUT/cmake.log; exit 3; }
bld() { cmake --build $B -j $(nproc) --target $1 > $OUT/build_$2.log 2>&1 || { say "build $2 FAIL"; grep -A5 error $OUT/build_$2.log | head -40; exit 3; }; cp -r $B/bin ${2}bin; say "build $2 ok"; }
bld "test-backend-ops llama ggml-vulkan ggml-cpu" base; patch -d src -p1 < fix.patch || exit 3; bld ggml-vulkan fix; python3 $H/instr_v3.py src || exit 3; bld ggml-vulkan instr
OPS=RMS_NORM,RMS_NORM_MUL_ADD,RMS_NORM_MUL_ROPE,RMS_NORM_MUL_GATE,RMS_NORM_SCALE,NORM_SCALE,RMS_NORM_JOIN,ADD_RMS_NORM,ADD_RMS_NORM_MUL
ops() { local l=$1 b=$2 icd=$3; shift 3; (cd $b; env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/$icd GGML_VK_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=. "$@" timeout 1200 ./test-backend-ops test -b Vulkan0 -o $OPS > $OUT/ops_$l.log 2>&1); local rc=$?; sed -i 's/\x1b\[[0-9;]*m//g' $OUT/ops_$l.log
  say "OPS $l rc $rc OK $(grep -c ': OK' $OUT/ops_$l.log) FAIL $(grep -c FAIL $OUT/ops_$l.log) | $(grep -E 'GGML_ASSERT|tests passed|TEST .*x limit|SELSUM' $OUT/ops_$l.log | cut -c1-150 | sort -u | tr '\n' ' ')"; }
A=radeon_icd.json; C=lvp_icd.json; S=GGML_VK_TEST_SEL=1
ops amd_base basebin $A X=1; ops amd_fix fixbin $A X=1; ops amd_native instrbin $A $S
for m in 2147483647 65536 65535; do ops amd_lim$m instrbin $A $S GGML_VK_TEST_MAX_WG=$m; done
grep -h '^SEL ' $OUT/ops_amd_lim65535.log | tee -a $R
ops lvp_base basebin $C X=1; ops lvp_fix fixbin $C X=1; ops lvp_sel instrbin $C $S
g++ -std=c++17 -O2 -w -Isrc/include -Isrc/ggml/include $H/repool_probe.cpp -o probe -Lbasebin -l:libllama.so -l:libggml.so -l:libggml-base.so || { say "probe FAIL"; exit 3; }
xz -dc $H/q4zero.gguf.xz > z.gguf || $PY -c "import lzma;open('z.gguf','wb').write(lzma.open('$H/q4zero.gguf.xz').read())"; $PY $H/fill_tiny.py src/gguf-py fill z.gguf q4fill.gguf || exit 4
D=$J/st; mkdir -p $D; pr() { local b=$1; shift; env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/$A GGML_VK_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$J/$b PROBE_BACKENDS=$J/$b PROBE_T=8 "$@"; }
pr basebin timeout 1500 ./probe q4fill.gguf Vulkan0 q8_0 512 list 262143,307831,400000 $D/v > $OUT/list.log 2>&1; say "fill rc $?"
for n in 262143 307831 400000; do for a in "base basebin 0" "fix instrbin 4294967295" "lim instrbin 65535" "cpu fixbin 0"; do set -- $a; ln -sf $D/v.$n.state $D/$1.$n.state; dv=Vulkan0; [ $1 = cpu ] && dv=cpu
  pr $2 $S GGML_VK_TEST_MAX_WG=$3 timeout 600 ./probe q4fill.gguf $dv q8_0 512 restore $n $D/$1.$n > $OUT/rs_$1_$n.log 2>&1; say "RESTORE $1 N=$n rc $? $(grep -E 'GGML_ASSERT|STEP OK|SELSUM|^SEL rms_norm_f32_sub' $OUT/rs_$1_$n.log | cut -c1-120 | tr '\n' ' ')"; done
  $PY - <<P | tee -a $R
import numpy as np
r=lambda a,s,d='Vulkan0': np.fromfile(f'$D/{a}.$n.{s}.{d}','f4')
for s in ('restore','restore700'):
    for a,d in (('fix','Vulkan0'),('lim','Vulkan0'),('cpu','cpu')):
        try: b=r('base',s); x=r(a,s,d); print('N=$n',s,a,'vs base: bits equal',bool((x.view('u4')==b.view('u4')).all()),'NMSE',float(((x-b)**2).sum()/(b**2).sum()))
        except Exception as e: print('N=$n',s,a,'missing',type(e).__name__)
P
done; rm -rf $D; gzip -f $OUT/*.log; say DONE
