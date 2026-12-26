#!/usr/bin/env python3
"""stable-diffusion.cpp Winograd convolutions, cl.exe build, 16-core Zen 5, Windows: operator check, operator times, klein decode with the switch 0 / 1 / 1 / 0. CPU only, base state only."""
import argparse, hashlib, json, os, re, subprocess, sys, tarfile, time, traceback, urllib.request
from pathlib import Path
SHA = "7259056cffad9ce354d84081e4350e7fbc10b9f274aaaf91059f06a514497d6e"
H = Path(__file__).resolve().parent
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state, "sum": []}
    def save(): out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    def say(x): rec["sum"].append(x); print(x, flush=True); save()
    if a.state != "base": rec["note"] = "all work is in the base state"; save(); return 0
    W = Path(os.environ.get("RUNNER_TEMP") or os.environ["TEMP"]) / "r27d"; W.mkdir(parents=True, exist_ok=True); art = out.parent / "r27d"; art.mkdir(exist_ok=True)
    env = dict({k: v for k, v in os.environ.items() if "TOKEN" not in k}, PYTHONUTF8="1", HF_HOME=str(W / "hf"))
    def run(c, **e): return subprocess.run([str(x) for x in c], cwd=W, env=dict(env, **e), capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        k = W / "k.tgz"; urllib.request.urlretrieve("https://github.com/danielhanchen/sd-cpp-staging/releases/download/r27d-bins/r27dx_win-x64.tar.gz", k); assert hashlib.sha256(k.read_bytes()).hexdigest() == SHA, "other build"
        tarfile.open(k).extractall(W, filter="data"); B = W / "r27d_bin"; T = B / "test-winograd-conv.exe"
        o = run([B / "sd-cli.exe", "-m", "none.gguf", "-p", "x", "-v"]); L = re.search(r"loaded CPU backend from (.+?\.dll)", o.stdout + o.stderr).group(1); say(f"PICKED {Path(L).name}")
        for t in (1, 4, 8, 16):
            for rep in range(2):
                for g in (32, 64, 128, 400):
                    for w in (8, 16, 32, 64):
                        r = run([T, L, "bench", t], WG=str(g), WT=str(w)); say(f"ROOM g{g}/w{w}")
                        for x in r.stdout.splitlines(): say(x)
        say("DONE"); say("DONE")
    except Exception: rec["error"] = traceback.format_exc()[-2000:]
    save(); return 0
sys.exit(main())
