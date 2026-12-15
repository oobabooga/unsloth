#!/bin/bash
# llrg GPU step: run gpu/job.py on plan_<RUN>.json (RUN = t1_rocm | t1_vulkan | t2_rocm | t2_vulkan | t2_xb).
# Bundles are public release assets fetched + sha256-checked by job.py (`url` + `sha256` payload items); the
# grafted test binaries and tiny GGUFs come from the prep job's artifact ($LLRG_ART). Perf models download
# anonymously from HF into one shared dir. No token is used.
# Usage: bash llrg/run.sh RUN [WORK]   (LLRG_DRY=1: local mechanics check, every GPU masked)
set +e
L="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="${1:?run name}"
W="${2:-${AMD_CI_WORK:?}}"
R="$W/llrg"
mkdir -p "$R/$RUN" "$R/perf" "$W/out/$RUN"
if [ ! -x "$W/venv/bin/python" ]; then
  python3 -m venv "$W/venv" && "$W/venv/bin/pip" -q install 'huggingface_hub>=0.30' hf_xet > "$W/out/pip_$RUN.log" 2>&1
fi
PY="$W/venv/bin/python"; [ -x "$PY" ] || PY=python3
export LLRG_ASSETS="$L/assets"; bash "$L/join_assets.sh" "$LLRG_ASSETS"
ln -sfn "$R/perf" "$R/$RUN/perf"
export LLRG_ROOT="$R" LLRG_ART="${LLRG_ART:-$W/prep/art}" LLRG_WORK="$R/$RUN" LLRG_OUT="$W/out/$RUN" LLRG_PLAN="$L/plan_$RUN.json"
export HF_HUB_DISABLE_TELEMETRY=1 HF_TOKEN="" HUGGING_FACE_HUB_TOKEN=""
echo "run $RUN: plan $LLRG_PLAN work $LLRG_WORK out $LLRG_OUT art $LLRG_ART"
"$PY" -u "$L/job.py"
rc=$?
echo "job.py $RUN rc=$rc"
test -s "$LLRG_OUT/results.json" && [ "$rc" = 0 ]
