# Radeon: base (main) against head (core + zoo patch): share of a small LoRA on the experts and ms; other backends; the illegal address at 16384 tokens; loss after the first update and held-out loss on a real model
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); bad=0
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
C=$(python -c "import importlib.util as u; print(u.find_spec('unsloth').submodule_search_locations[0])"); Z=$(python -c "import importlib.util as u; print(u.find_spec('unsloth_zoo').submodule_search_locations[0])"); echo "FROM $C $Z"
for a in base head; do mkdir -p $M/$a; cp -rL "$C" $M/$a/unsloth; cp -rL "$Z" $M/$a/unsloth_zoo; done
(cd $M/head && patch -p1 -s < $here/xlc.patch && patch -p1 -s < $here/xlz.patch) || { echo PATCH FAILED; exit 4; }
run(){ a=$1; t=$2; shift 2; ( cd $M; env HF_HUB_OFFLINE=1 PYTHONPATH=$M/$a "$@" timeout 6m python -u $here/share.py $f $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; [ $rc = 0 ] || bad=1; echo "== $t rc $rc at $SECONDS s"; grep -E "^(TREES|FORWARD|SHARE)|Error" $out/$t.log | cut -c1-420; }
make(){ f=$M/$1; shift; HF_HUB_OFFLINE=1 LAYERS=${n:-1} VOCAB=1 python $here/make.py $f "$@" > $f.log 2>&1 || { echo MAKE FAILED $f; tail -4 $f.log; bad=1; return 1; }; }
R="TOKENS=256,2048,8192 REP=9 HOW=eager"
for k in q3 gemma q4; do for b in b16 nf4; do [ $k$b = gemmanf4 -o $k$b = q4nf4 ] && continue; n=1; [ $k = q4 ] && n=3; a=$k; [ $k = q4 ] && a=; make ${k}_$b $a $b || continue
  run base ${k}_${b}_base1 $R; run head ${k}_${b}_head1 $R; run head ${k}_${b}_head2 $R; run base ${k}_${b}_base2 $R
  if [ $k$b = q3b16 ]; then run head ${k}_${b}_head_off $R UNSLOTH_LORA_FIRST_PEFT=0; run head ${k}_${b}_head_compiled $R HOW=compiled; run base ${k}_${b}_base_compiled $R HOW=compiled; run head ${k}_${b}_grouped_ours $R UNSLOTH_MOE_BACKEND=grouped_mm UNSLOTH_MOE_GROUPED_TRITON=1; run base ${k}_${b}_grouped_base $R UNSLOTH_MOE_BACKEND=grouped_mm; run head ${k}_${b}_grouped_head $R UNSLOTH_MOE_BACKEND=grouped_mm; fi; rm -rf "$f"; done; done
export HF_HUB_OFFLINE=0; first(){ a=$1; shift; PYTHONPATH=$M/$a TESTQ_OUT=$M/gr timeout 12m python -u $here/first.py "$@" > $out/first_$1.log 2>&1 < /dev/null; rc=$?; [ $rc = 0 ] || bad=1; echo "== first $1 rc $rc at $SECONDS s"; grep -E "^(SETUP|FIRST|AGAIN|COUNT|RUN|HELD32)|Error" $out/first_$1.log | cut -c1-600; }
mkdir -p $M/gr; first base base; first head head; first head fp32 fp32; first base base_again; first head eval
n=1; make small q3 b16 small && for i in 1 2 3 4 5 6; do run base crash_base$i TOKENS=16384 REP=13 HOW=eager AMD_SERIALIZE_KERNEL=$((i % 2 * 3)); run base crash_loop$i TOKENS=16384 REP=13 HOW=eager UNSLOTH_MOE_BACKEND=native_torch; done
echo XRDONE; exit $bad
