#!/bin/bash
# speed on a shared gfx1151 runner. MODE=ops: test-backend-ops perf of RMS_NORM and its fusions; MODE=model: Qwen4-35B-A3B llama-bench. Arms base / fix / base again, rotated.
MODE=$1; H=$(cd "$(dirname "$0")" && pwd); mkdir -p $AMD_CI_WORK/h; cp $H/* $AMD_CI_WORK/h/; H=$AMD_CI_WORK/h
cat $H/perf.patch >> $H/test.patch
[ $MODE = model ] && sed -i 's/--target llama-bench test-backend-ops test-llama-archs /--target llama-bench /' $H/amd_common.sh || sed -i 's/--target llama-bench test-backend-ops test-llama-archs /--target test-backend-ops /' $H/amd_common.sh
if [ $MODE = model ]; then ( python3 -m venv $AMD_CI_WORK/venv_d && $AMD_CI_WORK/venv_d/bin/pip install -q 'huggingface_hub[hf_xet]' && HF_XET_HIGH_PERFORMANCE=1 $AMD_CI_WORK/venv_d/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad --include 'UD-Q4_K_XL/*' --local-dir $AMD_CI_WORK/m ) > $AMD_CI_WORK/out/dl.log 2>&1 & DP=$!; fi
source $H/amd_common.sh; build_all; cd $J
declare -A B=([base]=basebin [fix]=fixbin [base_aa]=basebin)
ord() { case $(($1%3)) in 0) echo base fix base_aa;; 1) echo fix base_aa base;; 2) echo base_aa base fix;; esac; }
OPS=RMS_NORM,RMS_NORM_MUL_ADD,RMS_NORM_MUL_ROPE
if [ $MODE = ops ]; then
  (cd instrbin; GGML_VK_TEST_WG_LOG=1 LD_LIBRARY_PATH=. timeout 600 ./test-backend-ops perf -b Vulkan0 -o $OPS > $OUT/eng.log 2>&1); say "engagement rc $?"; grep WGMAX $OUT/eng.log | tee -a $R
  # compiled code of the norm shaders: base against fix (loop off) and against fix with the limit forced to 65535 (loop on, control)
  isa() { (cd $1; env $3 RADV_DEBUG=asm,nocache LD_LIBRARY_PATH=. timeout 300 ./test-backend-ops test -b Vulkan0 -o RMS_NORM,RMS_NORM_MUL_ADD,RMS_NORM_MUL_ROPE,RMS_NORM_SCALE > $OUT/isa_$2.txt 2>&1); say "isa $2 rc $? lines $(wc -l < $OUT/isa_$2.txt) $(grep 'tests passed' $OUT/isa_$2.txt | tr -d '\033')"; }
  isa basebin base; isa basebin base2; isa fixbin fix; isa instrbin loop GGML_VK_TEST_MAX_WG=65535
  $PY $H/isa.py $OUT | tee -a $R; gzip -f $OUT/isa_*.txt
  for r in $(seq 0 12); do for a in $(ord $r); do
    (cd ${B[$a]}; LD_LIBRARY_PATH=. timeout 600 ./test-backend-ops perf -b Vulkan0 -o $OPS --output sql 2>> $OUT/perf.err | grep '^INSERT' | sed "s/^/$a|$r|/" >> $OUT/perf.sql); done; say "round $r $(uptime | sed 's/.*load/load/')"; done
else
  wait $DP; say "download rc $? $(du -sh m | cut -f1)"; M=$(ls m/UD-Q4_K_XL/*-00001-of-*.gguf)
  GGML_VK_TEST_WG_LOG=1 LD_LIBRARY_PATH=$J/instrbin timeout 600 instrbin/llama-bench -m $M -dev Vulkan0 -ngl 99 -fa 1 -p 8192 -n 8 -r 1 > $OUT/eng.log 2>&1; say "engagement rc $?"; grep 'WGMAX.*rms' $OUT/eng.log | tee -a $R
  for r in $(seq 0 11); do for a in $(ord $r); do
    LD_LIBRARY_PATH=$J/${B[$a]} timeout 600 ${B[$a]}/llama-bench -m $M -dev Vulkan0 -ngl 99 -fa 1 -ub 512 -b 2048 -p 512,8192 -n 128 -r 2 -o jsonl 2>> $OUT/bench.err | sed "s/^{/{\"arm\": \"$a\", \"round\": $r, /" >> $OUT/bench.jsonl; done; say "round $r $(uptime | sed 's/.*load/load/')"; done
fi
$PY $H/judge.py $MODE $OUT | tee -a $R; gzip -f $OUT/*build*.log; say DONE
