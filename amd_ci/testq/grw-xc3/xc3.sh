# Radeon: is it the kernel alone, the memory around its operands, or a second program on the GPU? (main, unchanged)
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth_zoo').origin)" 2>/dev/null)" in *states/head*) echo SECOND ARM IS THE SAME CODE; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
{ uname -r; cat /sys/module/amdgpu/version /sys/module/amdgpu/parameters/cwsr_enable; grep -hE "cwsr|ctl_stack|gfx_target|simd_count|vgpr" /sys/class/kfd/kfd/topology/nodes/*/properties; echo "GPU programs now: $(ls /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)"; } 2>&1 | sed 's/^/HOST /'
one(){ t=$1; shift; ( cd $M; env "$@" timeout 150 python -u $here/k.py $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; l=$(grep -hE "^(OKAY|DIED|DIFF)" $out/$t.log | head -3 | cut -c1-260); echo "${l:-NO LINE $t rc $rc $(tail -1 $out/$t.log | cut -c1-200)} | at $SECONDS s"; }
round(){ p=$1; one ${p}plain$2 SEED=$2; one ${p}after$2 SEED=$2 AFTER=1; one ${p}arena$2 SEED=$2 ARENA=1 AFTER=1; one ${p}nocache$2 SEED=$2 PYTORCH_NO_CUDA_MEMORY_CACHING=1; }
for i in 1 2; do round alone_ $i; done
python -u $here/hog.py > $out/hog.log 2>&1 & H=$!; sleep 12; for i in 1 2; do round hog_ $i; done
for v in "STAGES=1" "BM=64 WARPS=8" "BN=32" "EVEN=0" "ENDS=0" "ROWS=32768" "K=32 BK=32" "N=128 BN=128"; do t=hog_v_$(echo $v | tr ' =' '__'); one $t SEED=1 AFTER=1 $v; done
python $here/make.py $M/small q3 b16 small > $out/make.log 2>&1
c(){ t=$1; shift; ( cd $M; env "$@" timeout 4m python -u $here/crash.py $M/small $t > $out/$t.log 2>&1 < /dev/null ); echo "$t $(grep -hE '^(OKAY|DIED|FAULT)' $out/$t.log | cut -c1-110 | tr '\n' ' ') | at $SECONDS s"; }
for i in 1 2 3; do c module_hog$i SEED=$i TRACE=1; done; kill $H; wait $H 2>/dev/null; sleep 3
for i in 1 2 3 4 5; do c module_alone$i SEED=$i TRACE=1 REP=60; done
one alone_log SEED=1 AFTER=1 AMD_LOG_LEVEL=1; grep -hiE "fault|address|error" $out/alone_log.log | head -5 | cut -c1-250
echo XC3DONE; exit 0
