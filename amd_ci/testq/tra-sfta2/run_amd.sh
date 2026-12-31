# run.sh small|full : generate and GRPO after SFT with some layers copied to the card, zoo before and after (two files differ, shared compile caches)
set -u; export UNSLOTH_DECODE_EXPERT_CACHE=1; python -m pip install -q gguf bitsandbytes trl datasets 2>&1 | tail -2; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p "$out"; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UNSLOTH_DISABLE_STATISTICS=1 CARD_GIB=11.6; BAD=0; T0=$SECONDS; MODE=${1:-full}
python -c "import torch, unsloth, unsloth_zoo, trl, gguf; print('ENVS', torch.__version__, trl.__version__, unsloth.__file__, unsloth_zoo.__file__); assert torch.cuda.is_available(), 'no card'" || exit 3
true; free -g | head -2; zoo=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth_zoo').origin)))" | tail -1)
d=$(mktemp -d); trap 'rm -rf "${d:?}"' EXIT; mkdir -p $d/old $d/m; cp -r $zoo/unsloth_zoo $d/old/; patch -s -R -p1 -d $d/old < $here/change.patch || { echo "BASE TREE, nothing to compare"; exit 0; }; NEWP=${PYTHONPATH:-}
c(){ [ $((SECONDS - T0)) -gt ${LAST:-2700} ] && { echo "SKIPPED $2: no time left"; return; }; if [ $1 = new ]; then export PYTHONPATH=$NEWP; else export PYTHONPATH=$d/old:$NEWP; fi; timeout ${LIMIT:-12m} python -u $here/sft_chat.py $d/m $2 $3 $4 > $out/$2.log 2>&1 < /dev/null; grep -hE "^(SETUP|SFT|CHAT|BACK|GRPO|GLOSS|GRAPHS|Unsloth: (offload|generate)) ?" $out/$2.log | cut -c1-1500 > $out/$2.txt; grep -hE "^(SFT|CHAT|GRPO|GLOSS)" $out/$2.txt | cut -c1-900; grep -q "^DONE" $out/$2.log || { echo "$2 FAILED"; grep -vE "it/s|examples/s" $out/$2.log | tail -14 | cut -c1-600; BAD=1; }; echo "T $2 $SECONDS"; }
gguf(){ rm -rf "${d:?}/m"; mkdir -p $d/m; python $here/gguf_fam.py $here/$1.xz $d/m/m.gguf || { echo "NO MODEL $1"; BAD=1; return 1; }; echo "T $1 $SECONDS"; }
long(){ if grep -q '"copied_to_the_card": \[\]' $out/$1.txt; then echo "NO COPY after $1: chats of 200 tokens from here"; export SFTLEN=200; return 1; fi; }
if [ $MODE = small ]; then
  export LAYERS=3 SEQ=512 SFTLEN=200 FORCE=1 NOLIFT=1 UNSLOTH_DECODE_EXPERTS_SHARE=1; gguf qw_xs && { c new s_new 3 2; c old s_old 3 2; c new s_none 0 2; }
  python $here/make.py $d/m2 small > $out/make.log 2>&1 && { rm -rf "${d:?}/m"; mv $d/m2 $d/m; c new f_new 3 2; c old f_old 3 2; c new f_none 0 2; } || { tail -5 $out/make.log; BAD=1; }
else
  gguf qw_iq2 && { c new i_n1 5 2; long i_n1 || c new i_n1b 5 2; c old i_o1 5 2; c new i_none 0 0; }
  rm -rf "${d:?}/m"; unset SFTLEN; VOCAB=31000 python $here/make.py $d/m > $out/make.log 2>&1 && { echo "T make $SECONDS"; c new b_n1 5 2; long b_n1 || c new b_n1b 5 2; c old b_o1 5 2; c new b_none 0 0; } || { tail -5 $out/make.log; BAD=1; }
  unset SFTLEN; [ $((SECONDS - T0)) -lt 2100 ] && gguf qw_q4kxl && { c new q_n1 5 1; c old q_o1 5 1; }
fi
[ $BAD = 0 ] && echo RUNDONE || exit 9
