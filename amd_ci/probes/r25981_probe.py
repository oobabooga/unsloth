import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
SUBMITTED = "948071247"
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True, type = Path); ap.add_argument("--out", required = True, type = Path)
args, _ = ap.parse_known_args()
arm = Path(__file__).parent / "r25981" / "arm.py"
def run(root, mode):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors = True) as d:
        out = os.path.join(d, "o.json")
        env = {**os.environ, "TRITON_CACHE_DIR": os.path.join(d, "cache"), "UNSLOTH_STUDIO_HOME": os.path.join(d, "home"), "UNSLOTH_CACHE_HOME": os.path.join(d, "home")}
        p = subprocess.run([sys.executable, str(arm), str(root), mode, out], env = env, cwd = d, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 900)
        r = json.load(open(out, encoding = "utf-8")) if os.path.exists(out) else {"error": f"no output, rc {p.returncode}"}
        r["log"] = (p.stdout + p.stderr)[-1500:]
        return r
obs = {"state": args.state, "arms": {m: run(args.checkout, m) for m in ("signed", "unsigned", "refused")}}
if args.state == "head":
    try:
        sub = args.checkout.parent / "submitted"
        g = ["git", "-C", str(args.checkout)]
        subprocess.run([*g, "fetch", "-q", "origin", "refs/pull/25981/head"], check = True)
        subprocess.run([*g, "worktree", "add", "-f", "--detach", str(sub), SUBMITTED], check = True)
        obs["submitted"] = {m: run(sub, m) for m in ("signed",)}
    except Exception as e:
        obs["submitted_error"] = str(e)[:300]
args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
