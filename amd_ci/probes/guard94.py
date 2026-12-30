#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""guard94.py, THIRD RUN (written 12-30 08:18, before it): is writing slower with the check of the free RAM (LLAMA_SERVER_RAM_GUARD) with ROCm on Windows? In the second run the arm with the check wrote about 12 % slower in every request, also the ones before RAM ran short; it was the first arm and ran once.
Now: one start that does not count (first use of the package), then off on on off off on, each the short-of-RAM test of run 2 with --load-mode none, Qwen4-35B UD-Q4_K_XL, the public package b13729-mix-8561dd4 as in run 2. Nothing else on the graphics chip (exclusive job).
LIMIT (main): writing with the check >= 0.99x. Measure: for each pair (off on) (on off) (off on) the mean over all requests of the same name (greedy, same text) of on / off, geometric; the verdict is the geometric mean of the three pairs. The noise is off against off. A miss takes the change out of the set."""
import argparse, json, os, re, shutil, socket, statistics, subprocess, sys, threading, time, urllib.request, zipfile
from pathlib import Path
import ram93 as R
TAG = "b13729-mix-8561dd4"; ZIP = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-rocm-gfx1151.zip" % (TAG, TAG); SHA = "e2154f865c5af073fea7526fc78738f7dd7b31310bfb63c729764d36c2c85c84"
TEST = os.environ.get("GUARD94_TEST")  # "server|model": a dry run of this script without a GPU
N_LINES = 20 if TEST else 270; log = R.log


def free_ram():
    if R.WIN: return R.mem()["ram"]
    return int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) >> 10


def start(exe, plan, files, guard, lf, mode="mmap"):
    v, w, i = [] if TEST else plan["argv"], [], 0
    while i < len(v):
        a = v[i]; i += 1
        if a in ("--port", "--host", "--api-key-file", "--slot-save-path", "--alias", "--fit", "--fit-target", "--fit-ctx", "--moe-cache-mib", "--parallel", "--mmproj"): i += 1; continue
        if a in ("--no-mmproj-offload", "--kv-unified"): continue
        w.append(str(files[a.rsplit("/", 1)[1]]) if "@MODELS@" in a else a)
    w += ["--parallel", "1", "--fit", "off", "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "4096", "--lazy-mode", "on", "--load-mode", mode]
    if TEST: w = ["-m", TEST.split("|")[1], "-c", "8192", "--parallel", "1", "--cache-ram", "8192", "--ctx-checkpoints", "4", "-t", "4", "--jinja"]
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = {k: x for k, x in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; env.update({} if TEST else {k: x for k, x in plan["env"].items() if k != "LLAMA_MAR"})
    env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", ""); env["LLAMA_SERVER_RAM_GUARD"] = str(guard); env["LLAMA_SERVER_CACHE_HYBRID_KEEP"] = "1"
    with open(lf, "w") as f: p = subprocess.Popen([str(exe), *w, "--host", "127.0.0.1", "--port", str(port)], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(exe.parent))
    t = time.time()
    while time.time() - t < 420:
        if p.poll() is not None: break
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3)).get("status") == "ok": return p, port, round(time.time() - t, 1)
        except OSError: pass
        time.sleep(.2)
    p.kill(); p.wait(); raise RuntimeError("no server: " + open(lf, errors="replace").read()[-1500:])


def run(exe, plan, files, kind, guard, lf):
    r = dict(kind=kind, guard=guard, reqs=[], failed=[], killed=None, low=1 << 30); p, port, r["load_s"] = start(exe, plan, files, guard, lf, "none" if kind == "shortN" else "mmap"); fl = None; done = []
    def watch():
        while p.poll() is None and not done:
            m = free_ram(); r["low"] = min(r["low"], m)
            if m < 500 and not TEST: r["killed"] = m; p.kill()
            time.sleep(.05)
    threading.Thread(target=watch, daemon=True).start()
    def post(name, k, n):
        body = dict(messages=[dict(role="user", content=R.text(k, n) + "\nWrite a story of about 250 words about a lighthouse.")], max_tokens=16 if TEST else 256, temperature=0, seed=1, chat_template_kwargs=dict(enable_thinking=False))
        try: y = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300))
        except Exception as e: r["failed"].append((name, repr(e)[:200])); return  # noqa: BLE001
        q = y["timings"]; r["reqs"].append(dict(name=name, prompt_n=q["prompt_n"], prompt=q["prompt_per_second"], write=q["predicted_per_second"], text=y["choices"][0]["message"]["content"], ram=free_ram()))
    try:
        time.sleep(1); post("warm", 1, 2); r["ready_ram"] = free_ram()
        if kind == "room":
            for k in range(10, 16): post("new %d" % k, k, N_LINES)
            for k in range(10, 16): post("back %d" % k, k, N_LINES)
        else:
            post("size a", 40, N_LINES); a = free_ram(); post("size b", 41, N_LINES); post("size c", 42, N_LINES); r["chat_mib"] = chat = max(20 if TEST else 150, (a - free_ram()) // 2)
            want = 1536 + chat * 7 // 2; m = free_ram() - want
            if not TEST and m > 256: fl = subprocess.Popen([getattr(sys, "_base_executable", None) or sys.executable, "-c", R.FILL, str(m)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); fl.stdout.readline(); time.sleep(2)
            r["filled"] = m; r["ram_after_fill"] = free_ram(); r["low"] = 1 << 30
            for k in range(20, 30): post("new %d" % k, k, N_LINES)
            for k in (28, 27, 20): post("back %d" % k, k, N_LINES)
    finally:
        r["ended"] = p.poll(); done.append(1)
        if p.poll() is None: p.kill()
        p.wait()
        if fl: fl.kill(); fl.wait()
    time.sleep(3); o = open(lf, encoding="utf-8", errors="replace").read(); r["dropped"] = sum(int(x) for x in re.findall(r"short of RAM: dropped the (\d+) oldest cached prompts", o)); r["skipped"] = len(re.findall(r"not cached: the system is short of RAM", o)); r["ckpts"] = len(re.findall(r"dropped the \d+ oldest of \d+ context checkpoints", o)); r["rocm"] = bool(re.search(r"ROCm0 model buffer size", o)); r["lines"] = [l[-240:] for l in o.splitlines() if "short of RAM" in l][:12]
    log(kind, guard, {k: v for k, v in r.items() if k not in ("reqs", "lines")}, [(q["name"], q["prompt_n"], round(q["prompt"]), round(q["write"], 1), q["ram"]) for q in r["reqs"]]); return r


def judge(runs):
    import math
    gm = lambda v: math.exp(sum(map(math.log, v)) / len(v)); w = [{q["name"]: q["write"] for q in r["reqs"]} for r in runs[1:]]; g = [r["guard"] for r in runs[1:]]
    def ratio(a, b, only=None): return gm([a[k] / b[k] for k in a if k in b and (only is None or only(k))])
    P = [(w[i], w[i + 1]) if g[i] else (w[i + 1], w[i]) for i in range(0, 5, 2)]; early = lambda k: k.startswith(("warm", "size")); off = [x for x, y in zip(w, g) if not y]; on = [x for x, y in zip(w, g) if y]
    out = {"order": g, "pairs on / off": [round(ratio(*p), 4) for p in P], "writing on / off": round(gm([ratio(*p) for p in P]), 4), "before RAM ran short": round(gm([ratio(*p, early) for p in P]), 4), "after": round(gm([ratio(*p, lambda k: not early(k)) for p in P]), 4), "off / off": [round(ratio(off[i], off[0]), 4) for i in (1, 2)], "on / on": [round(ratio(on[i], on[0]), 4) for i in (1, 2)], "median tokens/s": [round(statistics.median(x.values()), 1) for x in w], "dropped": [r["dropped"] for r in runs], "lowest RAM": [r["low"] for r in runs], "failed": [r["failed"] for r in runs], "killed": [r["killed"] for r in runs], "rocm": all(r["rocm"] for r in runs)}
    out["same words"] = [sum(p["text"] == q["text"] for p, q in zip(runs[1]["reqs"], r["reqs"])) for r in runs[2:]]
    out["VOID"] = not out["rocm"] or not all(r["dropped"] for r in runs[1:] if r["guard"]) or len(runs) != 7; out["LIMITS"] = {"writing >= 0.99x": out["writing on / off"] >= .99, "all answered with the check": not any(r["failed"] or r["killed"] for r in runs if r["guard"])}; return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state"); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", type=Path); a = ap.parse_args(); C = Path(os.environ.get("AMD_CI_WORK") or a.out.parent) / "ram93"; C.mkdir(parents=True, exist_ok=True); obs = dict(state=a.state, runs=[])
    if a.state == "base": obs["skip"] = "all arms run in one state, in turn on one machine"; a.out.write_text(json.dumps(obs), encoding="utf-8"); return 0
    plan = json.loads((R.HERE / "plans93.json").read_text(encoding="utf-8"))["M"]
    if TEST: exe, files = Path(TEST.split("|")[0]), {}
    else:
        log("disk free GB", shutil.disk_usage(C).free >> 30, R.mem()); files = {n: R.get(R.REPO + u, C / n, s) for u, n, s in R.FILES}; d = C / "pkg94"
        if not d.exists(): zipfile.ZipFile(R.get(ZIP, C / "p94.zip", None, SHA)).extractall(d)
        exe = next(d.rglob("llama-server" + R.EXE)); obs["device"] = R.devfree(exe)[1]; log(obs["device"])
    for i, (k, g) in enumerate([("shortN", x) for x in (0, 0, 1, 1, 0, 0, 1)]):
        obs["runs"].append(run(exe, plan, files, k, g, C / ("g94_%d.log" % i))); a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    obs["judge"] = judge(obs["runs"]); a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8"); log("JUDGE", json.dumps(obs["judge"])); return 0


if __name__ == "__main__": sys.exit(main())
