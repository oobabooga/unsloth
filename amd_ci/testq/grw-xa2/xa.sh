# Radeon: share of a small LoRA on the experts and ms per forward + backward, by backend; every tree in turn (base / head by the caller)
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; export HF_HUB_OFFLINE=1; M=$(mktemp -d); bad=0
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
run(){ t=$1; shift; ( cd $M; env "$@" timeout 7m python -u $here/share.py $f $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; [ $rc = 0 ] || bad=1; echo "== $t rc $rc at $SECONDS s"; grep -E "^(TREES|FORWARD|SHARE)|Error" $out/$t.log | cut -c1-420; }
for k in q3 gemma; do for b in b16 nf4; do f=$M/${k}_$b; LAYERS=1 VOCAB=1 python $here/make.py $f $k $b > $out/make_${k}_$b.log 2>&1 || { echo MAKE FAILED ${k}_$b; tail -4 $out/make_${k}_$b.log; bad=1; continue; }
  run ${k}_$b TOKENS=256,2048 REP=8 HOW=eager,compiled; run ${k}_${b}_grouped UNSLOTH_MOE_BACKEND=grouped_mm TOKENS=256,2048 REP=8 HOW=eager; run ${k}_${b}_loop UNSLOTH_MOE_BACKEND=native_torch TOKENS=256,2048 REP=8 HOW=eager; rm -rf $f; done; done
echo XADONE; exit $bad
