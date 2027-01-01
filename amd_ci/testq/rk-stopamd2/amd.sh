# The same diagnosis on gfx1151 (AMD CI).
here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); I="python -m pip install -q --no-cache-dir"; command -v uv > /dev/null && I="uv pip install -q"
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth').origin)")" in *states/base*) echo "BASE: nothing to run"; exit 0;; esac
python - <<'P' || { echo "NO CARD: rehearsed"; exit 0; }
import torch, sys; sys.exit(not torch.cuda.is_available())
P
$I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors ipykernel jupyter_client > $out/pip.log 2>&1; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0 compressed-tensors==0.20.1 >> $out/pip.log 2>&1
export PYTHONPATH=$M/site:${PYTHONPATH:-} HF_HOME=$M/hf UNSLOTH_COMPILE_LOCATION=$M/comp HF_HUB_OFFLINE=0
python -c "import unsloth, transformers, torch; print('ARM', unsloth.__version__, unsloth.__file__, transformers.__version__, torch.__version__)"
for v in "k20 UNSLOTH_GC_KEEP_LAYERS=20" "k20c UNSLOTH_GC_KEEP_LAYERS=20 UNSLOTH_BLOCK_COMPILE=1" "k28c UNSLOTH_GC_KEEP_LAYERS=28 UNSLOTH_BLOCK_COMPILE=1"; do set -- $v; n=$1; shift
  env "$@" UNSLOTH_COMPILE_LOCATION=$M/comp_$n DRY=1 timeout 700 python $here/kernel.py sft.py > $out/diag.$n.log 2>&1; echo "## $n"; cut -c1-1200 $out/diag.$n.log | grep -E "HOLD|MEM|NEXT|TREE"; done
grep -q "HOLD stop 1 gb" $out/diag.k20.log
