#!/usr/bin/env python3
"""stable-diffusion.cpp CPU engine, cl.exe build, on a 16-core Zen 5 with Windows: operator bits, packed F16 kernel off / on in whole renders, tiled against repacked Q4_K. CPU only, base state only."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile, traceback, urllib.request
from pathlib import Path
SHA = "ecfeedf0ebccbb6bfe125d7b68862a4dbc9417a1d792a8f4fd8e461e4e892feb"
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state}
    if a.state != "base": rec["note"] = "all work is in the base state"; out.write_text(json.dumps(rec), encoding="utf-8"); return 0
    W = Path(os.environ.get("RUNNER_TEMP") or os.environ["TEMP"]) / "strixwin"; W.mkdir(parents=True, exist_ok=True); art = out.parent / "strix"; art.mkdir(exist_ok=True); env = dict({k: v for k, v in os.environ.items() if "TOKEN" not in k}, PYTHONUTF8="1")
    try:
        k = W / "k.tgz"; urllib.request.urlretrieve("https://github.com/danielhanchen/sd-cpp-staging/releases/download/win5-test/f16u_win.tgz", k); assert hashlib.sha256(k.read_bytes()).hexdigest() == SHA
        tarfile.open(k).extractall(W, filter="data"); B = W / "pk" / "bin"
        def need(): return subprocess.run([str(B / "sd-cli.exe"), "--version"], cwd=B, capture_output=True).returncode in (0xC0000135, 3221225781, -1073741515)
        rec["needs_runtime"] = need()
        if rec["needs_runtime"]:   # no Visual C++ runtime on the machine: take the DLLs from the msvc-runtime wheel
            subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", str(W / "rt"), "msvc-runtime"], check=True); import zipfile
            for z in (W / "rt").glob("*.whl"):
                for n in zipfile.ZipFile(z).namelist():
                    if n.lower().endswith(".dll"): (B / Path(n).name).write_bytes(zipfile.ZipFile(z).read(n))
            rec["still_needs_runtime"] = need()
        rec["rc"] = {}; rec["sum"] = []
        for n, c, e in (("op", [str(W / "pk/run_op.py"), str(B), str(art / "ops.json")], {}), ("render", [str(W / "pk/run_f16.py"), str(B), str(art / "out.json")], {"F16_THREADS": "all,core", "F16_SEEDS": "0"})):
            r = subprocess.run([sys.executable, "-u", *c], cwd=W, env=dict(env, **e), capture_output=True, text=True, encoding="utf-8", errors="replace"); rec["rc"][n] = r.returncode
            (art / f"{n}.log").write_text(r.stdout + r.stderr, encoding="utf-8"); rec["sum"] += [x for x in r.stdout.splitlines() if x.startswith(("Z ", "DONE", "threads"))][-60:]
            if r.returncode: rec["error"] = n + ": " + (r.stdout + r.stderr)[-1200:]
            out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    except Exception: rec["error"] = traceback.format_exc()[-2000:]
    for f in art.glob("*.png"): f.unlink()
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8"); return 0
sys.exit(main())
