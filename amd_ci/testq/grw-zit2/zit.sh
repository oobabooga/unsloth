# zoo #4824: why do tokens after a prompt above the indexer's budget differ between base and head? base stops at 8 graphs and runs the other layers uncompiled; base with a limit of 64 compiles them all, as head does. Tokens and logits of the three against each other
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; export HF_HUB_OFFLINE=1 UNSLOTH_DISABLE_STATISTICS=1; M=$(mktemp -d)
python -m pip --version > /dev/null 2>&1 && I='python -m pip install -q' || I='uv pip install -q --python '$(which python)
$I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors > $out/pip.log 2>&1; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0 >> $out/pip.log 2>&1; tail -2 $out/pip.log
root(){ python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('$1').origin)))"; }; C=$(root unsloth); Z=$(root unsloth_zoo); case $Z in *states/head*) ;; *) echo "BASE: nothing to run"; echo ZITDONE; exit 0;; esac
for a in head base; do mkdir -p $M/$a; cp -r $C/unsloth $Z/unsloth_zoo $M/$a/; [ -d $Z/unsloth_zoo_downloads ] && cp -r $Z/unsloth_zoo_downloads $M/$a/; done; patch -R -s -p1 -d $M/base < $here/zi.diff || exit 4; echo "TREES MADE"
export PYTHONPATH=$M/site:${PYTHONPATH:-}; LAYERS=40 EXPERTS=16 python $here/make.py $M/qw > $out/make.log 2>&1; grep MADE $out/make.log || { tail -5 $out/make.log; exit 5; }
run(){ tag=$1; arm=$2; w=$(mktemp -d); ( cd $w; env PYTHONPATH=$M/$arm:$PYTHONPATH KEEP=$M/$tag.pt NEW=48 LONG=3000 RL=$3 timeout 12m python -u $here/dec.py $M/qw $tag > $out/$tag.log 2>&1 < /dev/null ); echo "== $tag rc $? at $SECONDS s"; grep -hE "^(GEN|TREES|LIMIT)|recompile_limit" $out/$tag.log | cut -c1-420 || tail -8 $out/$tag.log | cut -c1-300; }
run base base ""; run head head ""; run base64 base 64; run head2 head ""
for p in base:head base:base64 head:base64 head:head2; do python $here/cmp.py $p $M/${p%%:*}.pt $M/${p##*:}.pt; done
echo ZITDONE; exit 0
