# Radeon: which kernel ends a training step at 16,384 tokens with an illegal memory access (main, unchanged)
case "$(python -c 'pass' 2>/dev/null; python -c "import importlib.util as u; print(u.find_spec('unsloth_zoo').origin)")" in *states/head*) echo SECOND ARM IS THE SAME CODE; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
f=$M/small; python $here/make.py $f q3 b16 small > $out/make.log 2>&1 || { echo MAKE FAILED; tail -4 $out/make.log; exit 3; }
one(){ t=$1; shift; ( cd $M; env "$@" timeout 4m python -u $here/crash.py $f $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; echo "== $t rc $rc at $SECONDS s"; grep -E "^(OKAY|DIED|FAULT|BEFORE|LAUNCH)" $out/$t.log | cut -c1-1500; }
for i in 1 2 3 4 5; do one steps$i SEED=$i TOKENS=256,1024,4096,16384; one trace$i SEED=$i TRACE=1; one steptrace$i SEED=$i TRACE=1 TOKENS=256,4096,16384; one empty$i SEED=$i EMPTY=1; one emptytrace$i SEED=$i EMPTY=1 TRACE=1; one tok8192_$i SEED=$i TOKENS=8192; one loop$i SEED=$i UNSLOTH_MOE_BACKEND=native_torch TOKENS=256,4096,16384; one nocache$i SEED=$i TRACE=1 PYTORCH_NO_CUDA_MEMORY_CACHING=1 REP=8
  one nolora$i SEED=$i LORA=0; one fwd$i SEED=$i BACK=0; one notriton$i SEED=$i UNSLOTH_MOE_GROUPED_TRITON=0; [ $SECONDS -gt 1300 ] && break; done
f=$M/real; LAYERS=1 VOCAB=1 python $here/make.py $f q3 b16 > $out/make2.log 2>&1 && for i in 1 2 3; do one real_trace$i SEED=$i TRACE=1 TOKENS=8192,16384 REP=8; one real_plain$i SEED=$i TOKENS=8192,16384 REP=12; done
(dmesg 2>/dev/null || true) | grep -iE "amdgpu|fault" | tail -20 | cut -c1-200
echo XCDONE; exit 0
