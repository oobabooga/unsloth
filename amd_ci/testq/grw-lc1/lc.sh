# Does a recomputed layer need a graph of its own for its first forward? UNSLOTH_BLOCK_ONE_GRAPH=1 runs the recompute's graph there: seconds of step 1 with empty and filled caches, settled step, peak, losses
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; export HF_HUB_OFFLINE=1 UNSLOTH_DISABLE_STATISTICS=1; M=$(mktemp -d)
python -m pip --version > /dev/null 2>&1 && I='python -m pip install -q' || I='uv pip install -q --python '$(which python)
$I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors > $out/pip.log 2>&1; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0 >> $out/pip.log 2>&1; tail -2 $out/pip.log; export PYTHONPATH=$M/site:${PYTHONPATH:-}
C=$(python -c "import importlib.util as u; print(u.find_spec('unsloth').origin)"); case $C in *states/head*) ;; *) echo "BASE: nothing to run"; echo LCDONE; exit 0;; esac
{ LAYERS=8 EXPERTS=32 python $here/make.py $M/qw; LAYERS=6 EXPERTS=32 python $here/make.py $M/g26 gemma; } > $out/make.log 2>&1; grep MADE $out/make.log || tail -5 $out/make.log
run(){ tag=$1; one=$2; k=$M/c_$3; shift 3; mkdir -p $k; w=$(mktemp -d); ( cd $w; env UNSLOTH_BLOCK_ONE_GRAPH=$one TORCHINDUCTOR_CACHE_DIR=$k/ind TRITON_CACHE_DIR=$k/tri UNSLOTH_COMPILE_LOCATION=$k/comp "$@" > $out/$tag.log 2>&1 < /dev/null ); echo "== $tag rc $? at $SECONDS s"; grep -hE "^(RUN|BLOCKS)" $out/$tag.log | cut -c1-900 || tail -8 $out/$tag.log | cut -c1-300; }
for m in qw g26; do export UNSLOTH_GC_KEEP_LAYERS=2; i=0
for a in 0 1; do run $m.cold.$a $a $m$a env FIXED=1 LEN=512 STEPS=4 timeout 6m python -u $here/st.py $M/$m $m.cold.$a; done
for a in 0 1 1 0 0 1; do i=$((i+1)); run $m.warm$i.$a $a $m$a env FIXED=1 LEN=512 STEPS=24 timeout 5m python -u $here/st.py $M/$m $m.warm$i.$a; done; done
echo LCDONE; exit 0
