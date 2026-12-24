#!/bin/bash
# R19c2: where the extra step time of the LoRA-first route comes from. Public code and public models only, no key.
#   bash job.sh setup            own environment and files below $R (rented box)
#   bash job.sh run              about 13 min on the card alone; TOTAL seconds, then the remaining runs are skipped
#   PY=/path/to/python R=/some/folder bash job.sh pc      an environment that is there already (WSL2), nothing in it is changed
# exit 0 = done, 5 = something failed (never 7)
set -uo pipefail; H=$(cd "$(dirname "$0")" && pwd); R=${R:-/root/r19c}; O=${LEAN_OUT:-$R/out}; mkdir -p "$O" "$R"; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
fail() { echo "R19C2_FAILED $*"; exit 5; }
trees() { for t in unsloth zoo; do B=de432dd994a707488bc016882bd898c159127a6e; N=unsloth; [ $t = zoo ] && { B=2fe9fd9c95099e22f18044f69296d349bc2f43ee; N=unsloth-zoo; }
  [ -e "$R/$t/.patched2" ] && continue
  git init -q "$R/$t" && git -C "$R/$t" fetch -q --depth 1 "https://github.com/unslothai/$N" $B && git -C "$R/$t" checkout -q -f FETCH_HEAD && git -C "$R/$t" apply "$H/$t.patch" && { [ $t = unsloth ] || git -C "$R/$t" apply "$H/lengths.patch" "$H/pixels.patch"; } && touch "$R/$t/.patched2" || fail "source $t"; done; }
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
tiny() { mkdir -p "smoke$1"; cp *.py "smoke$1/"; (cd "smoke$1" && TINY=trl-internal-testing/tiny-Qwen3VLForConditionalGeneration timeout 900 "$PY" -u "${@:2}" > "../smoke$1.log" 2>&1); }
P=(); tiny 1 diag.py 4bit split micro textstep & P+=($!); tiny 2 trainer_time.py 4bit images8 & P+=($!); tiny 3 trainer_time.py bf16 dropout images2 & P+=($!); tiny 4 trainer_time.py bf16 text & P+=($!)   # together: nothing is timed here
for i in 1 2 3 4; do wait "${P[$((i - 1))]}" || { tail -30 "smoke$i.log"; fail "smoke $i"; }; done; cat smoke?.log > smoke.log; rm -rf ./smoke1 ./smoke2 ./smoke3 ./smoke4; echo "smoke ok, $((SECONDS - S0)) s"
grep -aq '"hook4bit": true' smoke.log || fail "unsloth-zoo without the 4-bit hook"
one() { left=$((TOTAL - SECONDS + S0)); f="$1_$(echo "${*:2}" | tr ' ' '_').log"; [ $left -gt 90 ] || { echo "SKIPPED $*, no time left"; return; }
  DIAG_S=$((left > ${EACH:-200} ? ${EACH:-200} : left)) timeout "${RUN_MAX:-420}" "$PY" -u "$1.py" "${@:2}" > "$f" 2>&1 || { rc=5; echo "RUN_FAILED $*"; tail -30 "$f"; }
  grep -aE '^(TREES|D_|T_)' "$f" | grep -av '^D_PROF ' || true; grep -a '^Unsloth: .*int8\|^Unsloth: .*4-bit' "$f" | cut -c1-250 || true; }
one trainer_time bf16 images8; one trainer_time 4bit images8; one diag bf16 split micro notext; one diag 4bit split micro notext
if [ "$1" = pc ]; then for a in "bf16 dropout images8" "4bit dropout images8" "bf16 images2" "4bit images2" "4bit text" "bf16 text" "4bit dropout text" "bf16 dropout text"; do one trainer_time $a; done; fi
gzip -f trace_*.json 2>/dev/null; echo "R19C2_DONE rc=$rc seconds=$((SECONDS - S0))"; exit $rc
