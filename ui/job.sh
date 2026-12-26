set -uo pipefail
W="$AMD_CI_WORK"; set -a; . "$W/pw.env"; set +a
export HF_HOME="$W/hf" WORKSPACE="$W/ws" STUDIO_REGRESS_PIN_SHAS="a7d712ed95904b5cd1ab008f4c6c3c7b5ca25684:b2be7baedcffa9b9ed912f0cfa47ffdb5114db36:small-quant-guard" PW_ENV_AUTO=0 UNSLOTH_REVIEW_CACHE=1
export UV_EXTRA_INDEX_URL="https://pypi.org/simple" UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}" PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/.cache/pip}"
export HOME="$W/home" UNSLOTH_SKIP_AUTOSTART=1
mkdir -p "$HOME" "$WORKSPACE" "$W/out"
"$W/pwenv/bin/python" -u "$GITHUB_WORKSPACE/ui/pr_ui_diff.py" --pr 26943 --repo "$W/tree" --root "$W/uidiff" --scene sampling_panel --needs-model \
  --expect "Thinking on. Qwen3.8-27B UD-IQ1_S: Min P 0 -> 0.01, Presence Penalty Off -> 1.5. Qwen3.8-27B UD-Q4_K_XL: every row the same." \
  --what "run settings, section Sampling" --scene-kwargs '{"models": [{"name": "Qwen3.8-27B", "label": "Qwen3.8-27B UD-IQ1_S", "repo": "unsloth/Qwen3.8-27B-GGUF", "variant": "UD-IQ1_S", "stand_in": ["unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-UD-Q4_K_XL.gguf"]}, {"name": "Qwen3.8-27B", "label": "Qwen3.8-27B UD-Q4_K_XL", "repo": "unsloth/Qwen3.8-27B-GGUF", "variant": "UD-Q4_K_XL", "stand_in": ["unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-UD-Q4_K_XL.gguf"]}]}' --studio-env "LD_LIBRARY_PATH="
rc=$?
mkdir -p "$W/out/ui"; for x in meta.json combined before after logs before_studio.log after_studio.log; do cp -r "$W/uidiff/$x" "$W/out/ui/" || true; done
exit $rc
