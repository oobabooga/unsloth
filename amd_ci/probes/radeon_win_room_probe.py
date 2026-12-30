#!/usr/bin/env python3
"""Probe: Studio's planned launch of Qwen4-35B-A3B UD-Q4_K_M for a 16 GB Radeon under Windows, run with
llama-server (ROCm) while winmem.so counts video memory the way AMD's Windows runtime does.
The launch follows from the checkout: the repaired one when its table names UD-Q4_K_M. Observes only."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
RELEASE = "b13729-mix-2232914"
REPO = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/"
FILES = ("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
         "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", "mmproj-BF16.gguf")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush = True)


def size_of(url):
    for k in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method = "HEAD"), timeout = 60) as r:
                return int(r.headers["Content-Length"])
        except OSError as e:
            say("retry size", url[-40:], repr(e)[:120])
            time.sleep(5 * (k + 1))
    raise RuntimeError(url)


def get_part(url, path, a, b):
    for k in range(8):
        try:
            req = urllib.request.Request(url, headers = {"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout = 120) as r, open(path, "r+b") as f:
                f.seek(a)
                got = 0
                while chunk := r.read(4 << 20):
                    f.write(chunk)
                    got += len(chunk)
            if got == b - a + 1:
                return
        except OSError as e:
            say("retry", path.name, a >> 20, repr(e)[:120])
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"{url} {a}-{b}")


def fetch(url, path):
    done = path.with_name(path.name + ".done")
    if done.exists():
        return
    path.parent.mkdir(parents = True, exist_ok = True)
    n, step, t0 = size_of(url), 256 << 20, time.time()
    with open(path, "wb") as f:
        f.truncate(n)
    with cf.ThreadPoolExecutor(12) as ex:
        list(ex.map(lambda a: get_part(url, path, a, min(n, a + step) - 1), range(0, n, step)))
    done.write_text(str(n), encoding = "utf-8")
    say(f"{path.name}: {n / 1e9:.1f} GB in {time.time() - t0:.0f} s")


def post(base, path, payload, timeout = 2400):
    req = urllib.request.Request(base + path, data = json.dumps(payload).encode(),
                                 headers = {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout = timeout) as r:
        return json.loads(r.read())


def corpus():
    root = Path(os.__file__).parent
    text = "\n\n".join(p.read_text(encoding = "utf-8", errors = "ignore") for p in sorted(root.glob("*.py")))
    return re.sub(r"[ \t]+\n", "\n", text)


def read_log(path):
    rows = []
    for line in path.read_text(encoding = "utf-8").splitlines():
        if line.startswith("#"):
            continue
        t, op, size, *kv = line.split()
        rows.append({"t": float(t), "op": op, "size": float(size),
                     **{k: float(v) for k, v in (x.split("=") for x in kv)}})
    return rows


def serve(name, launch, held, bundle, models, so, logs, tokens_of):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    argv = [a.replace("@MODELS@/unsloth__Qwen4-35B-A3B-GGUF", str(models)) for a in launch["argv"]]
    mem = logs / f"{name}_mem.log"
    mem.unlink(missing_ok = True)
    env = {**os.environ, **launch["env"], "LD_PRELOAD": str(so), "WM_LOG": str(mem), "WM_HELD": str(held),
           "LD_LIBRARY_PATH": f"{bundle}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    cmd = [str(bundle / "llama-server"), *argv, "--host", "127.0.0.1", "--port", str(port)]
    res = {"name": name, "argv": argv, "env": launch["env"], "held": held, "steps": [], "ready": False}
    ctx = int(argv[argv.index("-c") + 1])
    log = logs / f"{name}_server.log"
    base = f"http://127.0.0.1:{port}"
    with open(log, "w", encoding = "utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout = lf, stderr = subprocess.STDOUT, env = env, cwd = str(bundle))
        try:
            t0 = time.time()
            while time.time() - t0 < 1500 and proc.poll() is None:
                try:
                    with urllib.request.urlopen(base + "/health", timeout = 3) as r:
                        if r.status == 200:
                            res["ready"] = True
                            break
                except OSError:
                    time.sleep(1)
            res["load_s"] = round(time.time() - t0, 1)
            say(name, "ready" if res["ready"] else "NOT READY", res["load_s"], "s")
            marks = [("load", t0, time.time())]
            if res["ready"] and "ids" not in tokens_of:
                tokens_of["ids"] = post(base, "/tokenize", {"content": corpus()[:3_000_000]})["tokens"]
            ids, at = tokens_of.get("ids", []), 0
            plan = [("30K", 30000), ("short1", 60), ("short2", 400), ("8K", 8000), ("20K", 20000), ("45K", 45000),
                    ("90K", 90000), ("full", ctx - 700), ("27K", 27000), ("short3", 300)]
            for step, n in plan if res["ready"] else []:
                n = min(n, ctx - 700)
                if at + n > len(ids):
                    at = 0
                prompt, at, t1 = ids[at:at + n], at + n, time.time()
                row = {"step": step, "prompt": n}
                try:
                    r = post(base, "/completion", {"prompt": prompt, "n_predict": 128, "temperature": 0,
                                                   "cache_prompt": True, "ignore_eos": True})
                    tm = r.get("timings") or {}
                    row.update(read = round(tm.get("prompt_per_second") or 0, 1),
                               write = round(tm.get("predicted_per_second") or 0, 1),
                               read_n = tm.get("prompt_n"), wrote = tm.get("predicted_n"),
                               text = (r.get("content") or "")[:200])
                except Exception as e:  # noqa: BLE001
                    row["error"] = repr(e)[:300]
                marks.append((step, t1, time.time()))
                res["steps"].append(row)
                say(name, row["step"], row.get("read"), row.get("write"), row.get("error", ""))
                if proc.poll() is not None:
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout = 60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    res["exit_code"] = proc.returncode
    rows = read_log(mem) if mem.exists() else []
    res["mem_events"] = len(rows)
    for (step, a, b), row in zip(marks, [res.setdefault("load", {}), *res["steps"]]):
        seen = [r for r in rows if a <= r["t"] <= b]
        before = [r for r in rows if r["t"] < a][-1:]
        row["sysram_mib"] = max((r["sysram"] for r in before + seen), default = 0)
        row["lowest_left_mib"] = min((r["left"] for r in before + seen), default = None)
        row["landed"] = [r["size"] for r in seen if r["sys"] and r["op"] != "free"][:8]
    res["max_sysram_mib"] = max((r["sysram"] for r in rows), default = None)
    res["lowest_left_mib"] = min((r["left"] for r in rows), default = None)
    lines = log.read_text(encoding = "utf-8", errors = "replace").splitlines()
    keep = re.compile(r"MoE cache|buffer size|fit-target|KV cache|lend|grow|Device \d|layer-major|host lookups|error|abort", re.I)
    res["log"] = [x[:260] for x in lines if keep.search(x)][:120]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--held", default = "0")
    args = ap.parse_args()
    root = Path(os.environ.get("AMD_CI_WORK") or args.out.parent) / "radeon_win"
    models, bundle = root / "models", root / "bundle"
    root.mkdir(parents = True, exist_ok = True)
    say("free disk", shutil.disk_usage(root).free >> 30, "GiB, RAM",
        os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") >> 30, "GiB")
    if not (bundle / "llama-server").exists():
        arc = root / "app.tar.gz"
        fetch(f"https://github.com/unslothai/llama.cpp/releases/download/{RELEASE}/"
              f"app-{RELEASE}-linux-x64-rocm-gfx1151.tar.gz", arc)
        bundle.mkdir(exist_ok = True)
        with tarfile.open(arc) as t:
            t.extractall(bundle, filter = "data")
    so = root / "winmem.so"
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", "-o", str(so), str(DATA / "winmem.c"), "-ldl"], check = True)
    for f in FILES:
        fetch(REPO + f, models / f)
    source = (args.checkout / "studio/backend/core/inference/llama_cpp.py").read_text(encoding = "utf-8")
    table = source.split("_WINDOWS_RADEON_ROOMS = {", 1)[1].split("\n}\n", 1)[0]
    which = "new" if '"qwen4-35b-a3b-ud-q4_k_m"' in table else "old"
    launches = json.loads((DATA / "launches.json").read_text(encoding = "utf-8"))[which]
    obs = {"state": args.state, "launch": which, "release": RELEASE, "arms": {}}
    shared = {}
    for held in args.held.split(","):
        obs["arms"][held] = serve(f"{args.state}_{which}_{held}", launches[held], int(re.match(r"\d+", held)[0]), bundle, models, so,
                                  args.out.parent, shared)
        args.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
