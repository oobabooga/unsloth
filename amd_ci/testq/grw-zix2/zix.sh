# zoo #4824: do compiled and uncompiled indexers pick other tokens, and which is nearer to float32? Same inputs for all three at each of the 10 indexers of a 40 layer Qwen4
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; export HF_HUB_OFFLINE=1 UNSLOTH_DISABLE_STATISTICS=1; M=$(mktemp -d)
python -m pip --version > /dev/null 2>&1 && I='python -m pip install -q' || I='uv pip install -q --python '$(which python)
$I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors > $out/pip.log 2>&1; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0 >> $out/pip.log 2>&1; tail -2 $out/pip.log
root(){ python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('$1').origin)))"; }; C=$(root unsloth); Z=$(root unsloth_zoo); case $Z in *states/head*) ;; *) echo "BASE: nothing to run"; echo ZIXDONE; exit 0;; esac
for a in head; do mkdir -p $M/$a; cp -r $C/unsloth $Z/unsloth_zoo $M/$a/; [ -d $Z/unsloth_zoo_downloads ] && cp -r $Z/unsloth_zoo_downloads $M/$a/; done; echo "TREES MADE"
export PYTHONPATH=$M/site:${PYTHONPATH:-}; LAYERS=40 EXPERTS=16 python $here/make.py $M/qw > $out/make.log 2>&1; grep MADE $out/make.log || { tail -5 $out/make.log; exit 5; }
w=$(mktemp -d); ( cd $w; env PYTHONPATH=$M/head:$PYTHONPATH timeout 25m python -u $here/ix.py $M/qw > $out/ix.log 2>&1 < /dev/null ); echo "ix rc $?"; grep -E "^(IX|SUM|WORST|TOKENS)" $out/ix.log | cut -c1-900 || tail -12 $out/ix.log | cut -c1-300; grep -qE "^SUM" $out/ix.log || tail -12 $out/ix.log | cut -c1-300
echo ZIXDONE; exit 0
