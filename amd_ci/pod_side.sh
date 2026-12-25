set -x; cd "$1"; export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 UV_CACHE_DIR=$PWD/uvc
[ -f ~/.local/bin/uv ] || command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH
if [ "$2" = setup ]; then
  uv venv -q --python 3.12 v && . v/bin/activate
  uv pip install -q "torch==2.11.0" triton numpy setuptools --index-url https://repo.amd.com/rocm/whl/gfx120X-all/ || exit 1
  uv pip freeze | grep -E "^(torch|triton|numpy|sympy)" | grep -v @ > c.txt; cat c.txt
  uv pip install -q "transformers==5.12.1" "trl==1.15.0" "peft==0.21.3" "accelerate==1.16.0" "datasets==4.8.5" "bitsandbytes==0.50.2" sentencepiece protobuf psutil packaging hf_transfer tyro typing_extensions -c c.txt || \
  uv pip install -q transformers trl peft accelerate datasets bitsandbytes sentencepiece protobuf psutil packaging tyro -c c.txt || exit 1
  uv pip install -q --no-deps "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@main" || exit 1
  git init -q u; git -C u fetch -q --depth 60 https://github.com/unslothai/unsloth refs/pull/24933/head:pr main:mm || exit 1
  git -C u worktree add -q ../head pr; git -C u worktree add -q ../base mm; git -C u log -1 --oneline pr; git -C u log -1 --oneline mm
  python -c "import torch,triton;print(torch.__version__,triton.__version__,torch.cuda.get_device_properties(0))"
else
  . v/bin/activate; export HF_HOME=$PWD/hf; [ -n "$HF_HUB_CACHE" ] || export HF_HUB_CACHE=${DEGIMA_MODEL_CACHE:-/root/w/models/shared/hub}
  export HIP_VISIBLE_DEVICES=0
  run() { n=$1; tree=$2; shift 2; echo "=== $n"; PYTHONPATH=$PWD/$tree timeout 900 env "$@" 2>&1 | grep -vE "it/s|warn" | tail -25; }
  run bench head X=1 python probes/sdpa_bench.py --rounds 5 --out bench.json
  [ "$2" = bench ] && { echo JSONBEGIN; cat bench.json; exit 0; }
  run head_default head X=1 python pod_train.py head_default 3 hf 8192
  run head_chunk head UNSLOTH_ROCM_TILED_ATTENTION=0 python pod_train.py head_chunk 3 hf 8192
  run head_chunk_unsloth head UNSLOTH_ROCM_TILED_ATTENTION=0 python pod_train.py head_chunk_unsloth 2 unsloth 8192
  run base_default base X=1 python pod_train.py base_default 2 hf 8192
  run base_chunk base UNSLOTH_ROCM_TILED_ATTENTION=0 python pod_train.py base_torch 2 hf 8192
fi
