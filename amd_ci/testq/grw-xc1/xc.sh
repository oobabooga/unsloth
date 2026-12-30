# Radeon: which kernel ends a training step at 16,384 tokens with an illegal memory access (main, unchanged)
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
f=$M/small; python $here/make.py $f q3 b16 small > $out/make.log 2>&1 || { echo MAKE FAILED; tail -4 $out/make.log; exit 3; }
one(){ t=$1; shift; ( cd $M; env "$@" timeout 4m python -u $here/crash.py $f $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; echo "== $t rc $rc at $SECONDS s"; grep -E "^(OKAY|DIED|FAULT|BEFORE|LAUNCH)" $out/$t.log | cut -c1-1500; }
for i in 1 2 3 4 5; do one trace$i SEED=$i TRACE=1; one plain$i SEED=$i; one tok8192_$i SEED=$i TOKENS=8192; one nocache$i SEED=$i TRACE=1 PYTORCH_NO_CUDA_MEMORY_CACHING=1; one loop$i SEED=$i UNSLOTH_MOE_BACKEND=native_torch
  one nolora$i SEED=$i LORA=0; one fwd$i SEED=$i BACK=0; one nosdma$i SEED=$i HSA_ENABLE_SDMA=0; one noflat$i SEED=$i UNSLOTH_MOE_GROUPED_TRITON=0; [ $SECONDS -gt 1500 ] && break; done
f=$M/real; LAYERS=1 VOCAB=1 python $here/make.py $f q3 b16 > $out/make2.log 2>&1 && for i in 1 2 3; do one real_trace$i SEED=$i TRACE=1 TOKENS=8192,16384 REP=8; one real_plain$i SEED=$i TOKENS=8192,16384 REP=12; done
(dmesg 2>/dev/null || true) | grep -iE "amdgpu|fault" | tail -20 | cut -c1-200
echo XCDONE; exit 0
