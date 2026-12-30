# share of a small LoRA update that arrives in the output of the experts, on real sizes, and the path that runs
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; export HF_HUB_OFFLINE=1; S=$(cd $here/../src 2>/dev/null && pwd); M=$(mktemp -d)
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
[ -n "${S:-}" ] && export PYTHONPATH=$S/core:$S/zoo
for k in q3 gemma q4; do for b in b16 nf4; do a=""; [ $k = q4 ] || a=$k; n=2; [ $k = q4 ] && n=3; f=$M/${k}_$b; LAYERS=$n VOCAB=1 python $here/make.py $f $a $b > $out/make_${k}_$b.log 2>&1 || { echo MAKE FAILED ${k}_$b; tail -4 $out/make_${k}_$b.log; continue; }
  run(){ t=$1; shift; ( cd $M; env "$@" timeout 8m python -u $here/share.py $f $t > $out/$t.log 2>&1 < /dev/null ); echo "== $t rc $? at $SECONDS s"; grep -E "^(FORWARD|SHARE)|Error" $out/$t.log | cut -c1-420; }
  run ${k}_$b TOKENS=256,2048,8192; run ${k}_${b}_nofold UNSLOTH_MOE_LORA_FOLD=0 UNSLOTH_MOE_NF4_FUSED=0 TOKENS=2048,8192 HOW=eager; rm -rf $f; done; done
echo XLDONE
