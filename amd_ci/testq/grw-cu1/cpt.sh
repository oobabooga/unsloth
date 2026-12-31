# Settled SFT step before and after "each piece of a split block compiles once for all sizes", all rows of one length: base and head in turns, one process each
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; export TESTQ_OUT=$out HF_HUB_OFFLINE=1 SPY=0; M=$(mktemp -d)
CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); ZOO=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth_zoo').origin)))"); echo "CORE $CORE ZOO $ZOO"
case $CORE in *states/head*) ;; *) echo "base arm: nothing to do"; exit 0;; esac
BC=${CORE%/head*}/base${CORE##*states/head}; BZ=$ZOO; mkdir -p $M/zoo $M/zoo0; cp -r $ZOO/unsloth_zoo $M/zoo/; cp -r $ZOO/unsloth_zoo $M/zoo0/; BZ=$M/zoo0; patch -s -p1 -d $M/zoo < $here/zoo.diff; echo "PATCHED zoo rc $?"; ZOO=$M/zoo; ls -d $BC/unsloth $BZ/unsloth_zoo
python -m pip --version > /dev/null 2>&1 && I='python -m pip install -q' || I='uv pip install -q --python '$(which python)
$I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors > $out/pip.log 2>&1; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0 >> $out/pip.log 2>&1; S=$M/site
export PYTHONPATH=$S:${PYTHONPATH:-}; LAYERS=8 EXPERTS=32 python $here/make.py $M/qw > $out/make.log 2>&1; LAYERS=6 EXPERTS=32 python $here/make.py $M/g26 gemma >> $out/make.log 2>&1; grep MADE $out/make.log; ls $M/qw $M/g26 | tail -12
for m in ${MODELS:-g26}; do i=0; for a in base head base head head base base head head base; do i=$((i+1)); c=$CORE; z=$ZOO; [ $a = base ] && c=$BC && z=$BZ; w=$(mktemp -d); k=$M/c_$m$a; mkdir -p $k; n=44; [ $i -le 2 ] && n=4; tag=$m.$a.$i
( cd $w; env FIXED=1 LEN=512 STEPS=$n PYTHONPATH=$c:$z:$here:$PYTHONPATH NAMES_TAG=$tag TORCHINDUCTOR_CACHE_DIR=$k/ind TRITON_CACHE_DIR=$k/tri UNSLOTH_COMPILE_LOCATION=$k/comp timeout 200 python -u $here/sft.py $M/$m $tag attn > $out/$tag.log 2>&1 < /dev/null ); python - $out/$tag.log <<'P'
import json, sys, statistics as s
f = [json.loads(x[6:]) for x in open(sys.argv[1], errors = "replace") if x.startswith("FIRST ")]
if not f: print("NONE", sys.argv[1], open(sys.argv[1], errors = "replace").read()[-600:])
else:
    f = f[0]; r = f["rest"][2:] or f["rest"]; print("STEP", f["tag"], [x.strip()[6:] for x in open(sys.argv[1], errors = "replace") if x.startswith("TREES")], "first", f["first"], "second", f["second"], "median ms", round(1000 * s.median(r), 2), "low", round(1000 * min(r), 2), "peak", f["peak"], "graphs", f["graphs"], "loss", f["loss"][-1])
P
done; done; echo CPTDONE; exit 0
