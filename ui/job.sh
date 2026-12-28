set -uo pipefail
W="$AMD_CI_WORK"; set -a; . "$W/pw.env"; set +a
export HF_HOME="$W/hf"
[ -f "$GITHUB_WORKSPACE/ui/ex/ci.sh" ] && ( bash "$GITHUB_WORKSPACE/ui/ex/ci.sh" 2>&1 | tee "$W/out/ex.txt" )
"$W/pwenv/bin/python" -u "$GITHUB_WORKSPACE/ui/$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('script', 'run_scenes.py'))" "$GITHUB_WORKSPACE/ui/plan.json")" --plan "$GITHUB_WORKSPACE/ui/plan.json" --tree "$W/tree" --home "$W/studio" --out "$W/out/ui" --budget-min "${UI_BUDGET_MIN:-150}"
