# Layers with experts on the Triton kernels, small random Qwen4 and Qwen3 MoE, LoRA on the experts too, 4 and 16 bit: with the router's loss (non-reentrant checkpoint), 0 and 4 of 8 layers kept, block compile on and off: does the first backward raise, how many graphs. Then the usual checkpoint, 24 steps: settled step and losses
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; export TESTQ_OUT=$out HF_HUB_OFFLINE=1 SPY=0; M=$(mktemp -d)
python -m pip --version > /dev/null 2>&1 && I='python -m pip install -q' || I='uv pip install -q --python '$(which python)
$I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors > $out/pip.log 2>&1; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0 >> $out/pip.log 2>&1; tail -2 $out/pip.log; export PYTHONPATH=$M/site:${PYTHONPATH:-}
python -c 'import transformers, trl, peft, torch, unsloth_zoo; print("VERSIONS", transformers.__version__, trl.__version__, peft.__version__, torch.__version__, unsloth_zoo.__file__)' 2>&1 | tail -1
{ LAYERS=8 EXPERTS=32 python $here/make.py $M/qw b16; LAYERS=8 EXPERTS=32 python $here/make.py $M/q3 q3 b16; } > $out/make.log 2>&1; grep MADE $out/make.log
r(){ tag=$1; c=$M/$2; shift 2; mkdir -p $c; w=$(mktemp -d); ( cd $w; env NAMES_TAG=$tag HOME=$c TORCHINDUCTOR_CACHE_DIR=$c/ind TRITON_CACHE_DIR=$c/tri UNSLOTH_COMPILE_LOCATION=$c/comp "$@" > $out/$tag.log 2>&1 < /dev/null ); echo "== $tag rc $? at $SECONDS s"; grep -hE "^(FIRST|RAISED|KEEP|TUNED)" $out/$tag.log | cut -c1-900 || tail -8 $out/$tag.log | cut -c1-300; }
n(){ r $1.$2.nonre.keep$3.block${4:-on} c_$1$2 UNSLOTH_BLOCK_COMPILE=$4 UNSLOTH_GC_KEEP_LAYERS=$3 NONRE=1 LOAD=$2 LEN=512 STEPS=4 timeout 6m python -u $here/sft.py $M/$1 $1.$2.nonre.keep$3.block${4:-on}; }
for l in 4bit 16bit; do for k in 0 4; do n qw $l $k 0; n qw $l $k ""; done; n q3 $l 4 0; done
u(){ r $1.$2.usual.$3 c_$1$2 LOAD=$2 LEN=512 STEPS=24 timeout 6m python -u $here/sft.py $M/$1 $1.$2.usual.$3; }
for i in 1 2; do u qw 4bit $i; u qw 16bit $i; u q3 4bit $i; done
echo FAMDONE; exit 0
