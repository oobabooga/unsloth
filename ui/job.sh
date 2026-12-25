set -uo pipefail
W="$AMD_CI_WORK"; set -a; . "$W/pw.env"; set +a
export HF_HOME="$W/hf" WORKSPACE="$W/ws" STUDIO_REGRESS_PIN_SHAS="90ae36755db1fc815141b7ceb1e45de161450854:0bf35815b812e72794c9324673df73ff423621a0:qwen-thinking-sampling-cards" PW_ENV_AUTO=0 UNSLOTH_REVIEW_CACHE=1
export UV_EXTRA_INDEX_URL="https://pypi.org/simple" UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}" PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/.cache/pip}"
export HOME="$W/home" UNSLOTH_SKIP_AUTOSTART=1
mkdir -p "$HOME" "$WORKSPACE" "$W/out"
"$W/pwenv/bin/python" -u "$GITHUB_WORKSPACE/ui/pr_ui_diff.py" --pr 24050 --repo "$W/tree" --root "$W/uidiff" --scene sampling_panel --needs-model \
  --expect "Thinking on. Qwen3.6-27B: Temperature 0.6 -> 1, Presence Penalty 1.5 -> Off. Qwen3.5-4B: Temperature 0.6 -> 1, Presence Penalty stays 1.5. The other rows are the same." \
  --what "run settings, section Sampling" --scene-kwargs '{"models": [{"name": "Qwen3.6-27B", "repo": "unsloth/Qwen3.6-27B-GGUF", "variant": "UD-Q4_K_XL", "stand_in": ["unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-UD-Q4_K_XL.gguf"]}, {"name": "Qwen3.5-4B", "repo": "unsloth/Qwen3.5-4B-GGUF", "variant": "UD-Q4_K_XL"}]}' --studio-env "LD_LIBRARY_PATH="
rc=$?
mkdir -p "$W/out/ui"; for x in meta.json combined before after logs before_studio.log after_studio.log; do cp -r "$W/uidiff/$x" "$W/out/ui/" || true; done
exit $rc
