# H100: torch's grouped kernel against ours. First single products by rows per expert, then the whole experts module of Qwen3-30B sizes
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; export HF_HUB_OFFLINE=1; S=$(cd $here/../src 2>/dev/null && pwd); M=$(mktemp -d); bad=0
[ -n "${S:-}" ] && [ -d "$S/core" ] && export PYTHONPATH=$S/core:$S/zoo
python -m py_compile $here/h.py $here/share.py $here/make.py || exit 3
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
( cd $M; timeout 6m python -u $here/h.py ${SMALL:-} > $out/h.log 2>&1 < /dev/null ) || bad=1; grep -E "^(CARD|H |HDONE)|Error" $out/h.log | cut -c1-2600
run(){ t=$1; shift; ( cd $M; env "$@" timeout 4m python -u $here/share.py $f $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; [ $rc = 0 ] || bad=1; echo "== $t rc $rc at $SECONDS s"; grep -E "^(FORWARD|SHARE)|Error" $out/$t.log | cut -c1-460; }
R="TOKENS=256,512,1024,4096,16384"
for k in q3; do for b in b16 nf4; do f=$M/${k}_$b; LAYERS=1 VOCAB=1 python $here/make.py $f $k $b ${SMALL:-} > $out/make_${k}_$b.log 2>&1 || { echo MAKE FAILED ${k}_$b; tail -4 $out/make_${k}_$b.log; bad=1; continue; }
  run ${k}_${b}_auto1 $R HOW=eager; run ${k}_${b}_ours1 UNSLOTH_MOE_GROUPED_TRITON=1 $R HOW=eager; run ${k}_${b}_ours2 UNSLOTH_MOE_GROUPED_TRITON=1 $R HOW=eager; run ${k}_${b}_auto2 $R HOW=eager; rm -rf $f; done; done
echo XHDONE; exit $bad
