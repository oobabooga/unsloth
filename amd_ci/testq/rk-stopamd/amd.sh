# The same diagnosis on gfx1151 (AMD CI).
here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); I="python -m pip install -q --no-cache-dir"; command -v uv > /dev/null && I="uv pip install -q"
python - <<'P' || { echo "NO CARD: rehearsed"; exit 0; }
import torch, sys; sys.exit(not torch.cuda.is_available())
P
$I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors ipykernel jupyter_client > $out/pip.log 2>&1; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0 compressed-tensors==0.20.1 >> $out/pip.log 2>&1
export PYTHONPATH=$M/site:${PYTHONPATH:-} HF_HOME=$M/hf UNSLOTH_COMPILE_LOCATION=$M/comp HF_HUB_OFFLINE=0
python -c "import unsloth, transformers, torch; print('ARM', unsloth.__version__, unsloth.__file__, transformers.__version__, torch.__version__)"
DRY=1 timeout 1200 python $here/kernel.py sft.py > $out/diag.log 2>&1; cut -c1-1500 $out/diag.log | tail -150; grep -q "HOLD stop 1 gb" $out/diag.log
