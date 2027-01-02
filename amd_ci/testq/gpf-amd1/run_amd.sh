# first-step profile, one cold process per line; WARM = the same again with the compile caches of the run before
cd "$(dirname "$0")"; H=$PWD; export UNSLOTH_FP16_INIT_SCALE=256 WANDB_DISABLED=true PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}; O=${TESTQ_OUT:-$PWD/out}; mkdir -p $O q4src
C=$(python -c "import importlib.util as u; print(u.find_spec(\"unsloth\").origin)"); case $C in *states/head*) ;; *) echo "BASE: nothing to run"; exit 0;; esac
M=$(mktemp -d); python -m pip --version > /dev/null 2>&1 && I='python -m pip install -q' || I='uv pip install -q --python '$(which python)
$I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors pillow > $O/pip.log 2>&1; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0 >> $O/pip.log 2>&1; export PYTHONPATH=$M/site:${PYTHONPATH:-}
nproc; free -g | sed -n 2p; true
python -c "
from huggingface_hub import snapshot_download as s
s('unsloth/Qwen4-35B-A3B', local_dir='q4src', ignore_patterns=['*.safetensors*','README*','LICENSE','.git*'])"
python q4_make.py q4src q4tiny 2>&1 | grep -E 'MADE|Error' || exit 9
bad=0
one() { n=$1; home=$2; mode=$3; model=$4; bits=$5; steps=$6; mkdir -p homes/$home; t=$SECONDS
  HOME=$H/homes/$home TORCH_LOGS=recompiles TORCH_LOGS_OUT=$O/$n.rec timeout 1100 python prof.py $mode $model $bits $O/$n $steps > $O/$n.log 2>&1; rc=$?; echo "== $n rc $rc $((SECONDS - t)) s"; [ $rc = 0 ] || { bad=1; tail -8 $O/$n.log | cut -c1-400; }
  python an.py $O/$n.json > $O/$n.txt 2>&1; head -60 $O/$n.txt | cut -c1-190; rm -rf $O/${n}_o; }
source ./list_amd.sh
echo ALLDONE $bad; exit $bad
