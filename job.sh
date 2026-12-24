#!/bin/bash
# R19c2: where the extra step time of the LoRA-first route comes from. Public code and public models only, no key.
#   bash job.sh setup            own environment and files below $R (rented box)
#   bash job.sh run              about 12 min on the card alone; TOTAL seconds, then the remaining runs are skipped
#   PY=/path/to/python R=/some/folder bash job.sh pc      an environment that is there already (WSL2), nothing in it is changed
# exit 0 = done, 5 = something failed (never 7)
set -uo pipefail; H=$(cd "$(dirname "$0")" && pwd); R=${R:-/root/r19c}; O=${LEAN_OUT:-$R/out}; mkdir -p "$O" "$R"; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
fail() { echo "R19C2_FAILED $*"; exit 5; }
trees() { for t in unsloth zoo; do B=de432dd994a707488bc016882bd898c159127a6e; N=unsloth; [ $t = zoo ] && { B=2fe9fd9c95099e22f18044f69296d349bc2f43ee; N=unsloth-zoo; }
  [ -e "$R/$t/.patched" ] && continue
  git init -q "$R/$t" && git -C "$R/$t" fetch -q --depth 1 "https://github.com/unslothai/$N" $B && git -C "$R/$t" checkout -q -f FETCH_HEAD && git -C "$R/$t" apply "$H/$t.patch" && touch "$R/$t/.patched" || fail "source $t"; done; }
case ${1:-} in
setup)
  export HF_HOME=$R/hf UV_CACHE_DIR=$R/uv PATH="$R/bin:$HOME/.local/bin:$PATH"; PY=$R/venv/bin/python
  command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$R/bin" INSTALLER_NO_MODIFY_PATH=1 sh > "$O/uv.log" 2>&1; command -v uv > /dev/null || fail uv
  [ -x "$PY" ] || uv venv -q --python 3.12 "$R/venv" || fail venv
  uv pip install -q --python "$PY" torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130 || fail torch
  uv pip install -q --python "$PY" unsloth datasets pillow || fail packages
  uv pip freeze --python "$PY" > "$O/freeze.txt"; trees
  "$PY" - <<'P' || fail "card or model"
import torch; assert torch.cuda.is_available(); print("SETUP torch", torch.__version__, torch.cuda.get_device_name(0))
from huggingface_hub import snapshot_download as s
s("unsloth/Qwen3-VL-2B-Instruct"); s("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration"); s("unsloth/LaTeX_OCR", repo_type="dataset")
P
  exit 0;;
run) PY=$R/venv/bin/python; export HF_HOME=$R/hf;;
pc) [ -x "${PY:-}" ] || fail "set PY"; trees;;
*) fail "setup, run or pc";;
esac
export PYTHONPATH="$R/unsloth:$R/zoo"; cp "$H"/*.py "$O/"; cd "$O" || fail out; rc=0; S0=$SECONDS; TOTAL=${TOTAL:-780}
TINY=trl-internal-testing/tiny-Qwen3VLForConditionalGeneration timeout 600 "$PY" -u diag.py 4bit split micro textstep > smoke.log 2>&1 || { tail -30 smoke.log; fail smoke; }
grep -aq '"hook4bit": true' smoke.log || fail "unsloth-zoo without the 4-bit hook"
for a in "4bit split micro" "bf16 textstep split micro" "bf16 dropout textstep notext" "4bit dropout notext"; do
  left=$((TOTAL - SECONDS + S0)); f="diag_${a// /_}.log"; [ $left -gt 90 ] || { echo "SKIPPED $a, no time left"; continue; }
  DIAG_S=$((left > ${EACH:-200} ? ${EACH:-200} : left)) timeout "${RUN_MAX:-420}" "$PY" -u diag.py $a > "$f" 2>&1 || { rc=5; echo "RUN_FAILED $a"; tail -30 "$f"; }
  grep -aE '^(TREES|D_)' "$f" | grep -av '^D_PROF ' || true
done
if [ "$1" = pc ]; then for e in UNSLOTH_LORA_BASE_INT8=0 UNSLOTH_GC_KEEP_MAX_GB=0; do echo "== text step with $e"; f="diag_text_${e%%=*}.log"
  env "$e" timeout "${RUN_MAX:-420}" "$PY" -u diag.py bf16 textstep textonly > "$f" 2>&1 || { rc=5; echo "RUN_FAILED $e"; tail -30 "$f"; }; grep -aE '^D_' "$f" | grep -av '^D_PROF ' || true; done; fi
gzip -f trace_*.json 2>/dev/null; echo "R19C2_DONE rc=$rc seconds=$((SECONDS - S0))"; exit $rc
