set -uo pipefail
W="$AMD_CI_WORK"; set -a; . "$W/pw.env"; set +a
export HF_HOME="$W/hf"
"$W/pwenv/bin/python" -u "$GITHUB_WORKSPACE/ui/drive.py" 2>&1 | tee "$W/out/drive.log"
