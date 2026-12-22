#!/bin/bash
# correctness on a shared gfx1151 runner: op tests, re-pool of 76,957 blocks with the native x limit (base) against the 65535 limit (fix), group counts
source "$(dirname "$0")/amd_common.sh"; build_all
ops() { local b=$1 l=$2; shift 2; (cd $J/$b; env "$@" LD_LIBRARY_PATH=$J/$b timeout 1500 ./test-backend-ops test -b Vulkan0 -o RMS_NORM,RMS_NORM_MUL_ADD,RMS_NORM_MUL_ROPE,RMS_NORM_MUL_GATE,RMS_NORM_SCALE,RMS_NORM_JOIN,ADD_RMS_NORM,ADD_RMS_NORM_MUL > $OUT/ops_$l.log 2>&1); local rc=$?
  sed -i 's/\x1b\[[0-9;]*m//g' $OUT/ops_$l.log; say "OPS $l rc $rc OK $(grep -c ': OK' $OUT/ops_$l.log) FAIL $(grep -c FAIL $OUT/ops_$l.log) | $(grep -E 'GGML_ASSERT|WGOVER|tests passed' $OUT/ops_$l.log | head -3 | cut -c1-160 | tr '\n' ' ')"; }
ops basebin base; ops fixbin fix; ops instrbin fix_lim65535 GGML_VK_TEST_MAX_WG=65535; ops instrbin fix_lim7 GGML_VK_TEST_MAX_WG=7
g++ -std=c++17 -O2 -w -Isrc/include -Isrc/ggml/include $H/repool_probe.cpp -o probe -Lbasebin -l:libllama.so -l:libggml.so -l:libggml-base.so || exit 3
$PY -c "import lzma;open('z.gguf','wb').write(lzma.open('$H/q4zero.gguf.xz').read())"; $PY $H/fill_tiny.py src/gguf-py fill z.gguf q4fill.gguf || exit 4; say "model $(sha256sum q4fill.gguf | cut -c1-16)"
D=$J/st; mkdir -p $D; pr() { local b=$1; shift; env LD_LIBRARY_PATH=$J/$b PROBE_BACKENDS=$J/$b PROBE_T=8 "$@"; }
pr basebin timeout 1500 ./probe q4fill.gguf Vulkan0 q8_0 512 list 262143,307831,400000 $D/v > $OUT/list.log 2>&1; say "list (base, native limit) rc $?"; grep -v -E 'tok/s|load_backend' $OUT/list.log | tail -14 | tee -a $R
for n in 262143 307831 400000; do
  for a in "base basebin 0" "fix fixbin 0" "fixlim instrbin 65535" "cpu fixbin 0"; do set -- $a; ln -sf $D/v.$n.state $D/$1.$n.state; dv=Vulkan0; [ $1 = cpu ] && dv=cpu; E=(); [ $3 = 0 ] || E=(GGML_VK_TEST_MAX_WG=$3 GGML_VK_TEST_WG_LOG=1)
    pr $2 "${E[@]}" timeout 600 ./probe q4fill.gguf $dv q8_0 512 restore $n $D/$1.$n > $OUT/rs_$1_$n.log 2>&1; say "RESTORE $1 N=$n rc $? $(grep -E 'GGML_ASSERT|STEP OK|WGMAX rms' $OUT/rs_$1_$n.log | cut -c1-160 | tr '\n' ' ')"; done
  $PY - <<P | tee -a $R
import numpy as np
r=lambda a,s,d='Vulkan0': np.fromfile(f'$D/{a}.$n.{s}.{d}','f4')
for s in ('restore','restore700'):
    b=r('base',s)
    for a,d in (('fix','Vulkan0'),('fixlim','Vulkan0'),('cpu','cpu')):
        try: x=r(a,s,d); print('N=$n',s,a,'vs base: bits equal',bool((x.view('u4')==b.view('u4')).all()),'NMSE',float(((x-b)**2).sum()/(b**2).sum()))
        except Exception as e: print('N=$n',s,a,'missing',type(e).__name__)
P
done
mkdir -p tiny; (cd fixbin; LD_LIBRARY_PATH=. timeout 1200 ./test-llama-archs -o $J/tiny > $OUT/tiny.log 2>&1); say "tiny models $(ls tiny | wc -l)"; cp q4fill.gguf tiny/qwen4exp-slim.gguf
pr instrbin timeout 2700 $PY $H/wg_audit.py $J/probe tiny $OUT "${SHIP:-^qwen4exp}" 2>&1 | tee -a $R
rm -f $OUT/x_*; tar czf $OUT/wg_logs.tgz -C $OUT $(cd $OUT; ls | grep '^wg_.*log$') && rm -f $OUT/wg_*.log; gzip -f $OUT/*.log; rm -rf $D tiny; say DONE
