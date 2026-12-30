#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""guard94.py: llama-server's check of the free RAM before it saves a chat (LLAMA_SERVER_RAM_GUARD) with a ROCm card on Windows, where it is off by default.
Written before the run. Qwen4-35B-A3B UD-Q4_K_XL, all layers on the GPU, experts mapped from the file with an expert cache of 4,096 MiB (the case that stalls the GPU on Linux), one chat slot, --cache-ram 8192.
ROOM: eight starts, check off and on in the order 0 1 1 0 0 1 1 0; six chats of about 8,000 tokens, then back to each. SHORT: after the start another program takes the RAM until 1,536 MiB plus about three and a half chats are free; ten chats, then back to the last two and the first; check on, then off.
LIMITS: (1) every request with the check on is answered; (2) SHORT on: chats are dropped, the last two are still there (under 600 tokens read), the first is read again, lowest free RAM >= 1,024 MiB; (3) ROOM: the check drops nothing, the same tokens are read and the same replies come as without it; (4) writing with it >= 0.99x (median of all requests), prompts reported. VOID: SHORT off does not go below the lowest RAM of SHORT on, or the model is not on the GPU.
This GPU shares the RAM: a separate card is not measured."""
import argparse, json, os, re, shutil, socket, statistics, subprocess, sys, threading, time, urllib.request, zipfile
from pathlib import Path
import ram93 as R
TAG = "b13729-mix-8561dd4"; ZIP = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-rocm-gfx1151.zip" % (TAG, TAG); SHA = "e2154f865c5af073fea7526fc78738f7dd7b31310bfb63c729764d36c2c85c84"
TEST = os.environ.get("GUARD94_TEST")  # "server|model": a dry run of this script without a GPU
N_LINES = 20 if TEST else 270; log = R.log


def free_ram():
    if R.WIN: return R.mem()["ram"]
    return int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) >> 10


def start(exe, plan, files, guard, lf):
    v, w, i = [] if TEST else plan["argv"], [], 0
    while i < len(v):
        a = v[i]; i += 1
        if a in ("--port", "--host", "--api-key-file", "--slot-save-path", "--alias", "--fit", "--fit-target", "--fit-ctx", "--moe-cache-mib", "--parallel", "--mmproj"): i += 1; continue
        if a in ("--no-mmproj-offload", "--kv-unified"): continue
        w.append(str(files[a.rsplit("/", 1)[1]]) if "@MODELS@" in a else a)
    w += ["--parallel", "1", "--fit", "off", "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "4096", "--lazy-mode", "on", "--load-mode", "mmap"]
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
    r = dict(kind=kind, guard=guard, reqs=[], failed=[], killed=None, low=1 << 30); p, port, r["load_s"] = start(exe, plan, files, guard, lf); fl = None; done = []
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
            a = free_ram(); post("size a", 40, N_LINES); post("size b", 41, N_LINES); post("size c", 42, N_LINES); r["chat_mib"] = chat = max(20 if TEST else 150, (a - free_ram()) // 3)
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
    on, off = ([r for r in runs if r["kind"] == "room" and r["guard"] == g] for g in (1, 0)); s1, s0 = (next(r for r in runs if r["kind"] == "short" and r["guard"] == g) for g in (1, 0)); med = lambda rs, k: statistics.median(q[k] for r in rs for q in r["reqs"] if q["name"] != "warm")
    back = {q["name"]: q["prompt_n"] for q in s1["reqs"] if q["name"].startswith("back")}; same = lambda k: [q[k] for q in on[0]["reqs"]] == [q[k] for q in off[0]["reqs"]]; per = [statistics.median(q["write"] for q in r["reqs"] if q["name"] != "warm") for r in off]
    out = dict(answered=not any(r["failed"] or r["killed"] for r in [*on, s1]), short_drops=s1["dropped"] + s1["skipped"], short_back=back, short_low=(s1["low"], s0["low"], s0["killed"], len(s0["failed"])), room_drops=sum(r["dropped"] + r["skipped"] for r in on), room_same_tokens=same("prompt_n"), room_same_text=same("text"), write_x=round(med(on, "write") / med(off, "write"), 4), prompt_x=round(med(on, "prompt") / med(off, "prompt"), 4), write_off_spread=round(max(per) / min(per), 4), rocm=all(r["rocm"] for r in runs))
    b = list(back.values()); out["LIMITS"] = {"1 answered": out["answered"], "2 drops the right chats": out["short_drops"] > 0 and len(b) == 3 and b[0] < 600 and b[1] < 600 < b[2] and s1["low"] >= 1024, "3 nothing lost with room": out["room_drops"] == 0 and out["room_same_tokens"] and out["room_same_text"], "4 writing >= 0.99x": out["write_x"] >= 0.99}; out["VOID"] = not out["rocm"] or not (s0["killed"] or s0["low"] < s1["low"]); return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state"); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", type=Path); a = ap.parse_args(); C = Path(os.environ.get("AMD_CI_WORK") or a.out.parent) / "ram93"; C.mkdir(parents=True, exist_ok=True); obs = dict(state=a.state, runs=[])
    if a.state == "base": obs["skip"] = "all arms run in one state, in turn on one machine"; a.out.write_text(json.dumps(obs), encoding="utf-8"); return 0
    plan = json.loads((R.HERE / "plans93.json").read_text(encoding="utf-8"))["M"]
    if TEST: exe, files = Path(TEST.split("|")[0]), {}
    else:
        log("disk free GB", shutil.disk_usage(C).free >> 30, R.mem()); files = {n: R.get(R.REPO + u, C / n, s) for u, n, s in R.FILES}; d = C / "pkg94"
        if not d.exists(): zipfile.ZipFile(R.get(ZIP, C / "p94.zip", None, SHA)).extractall(d)
        exe = next(d.rglob("llama-server" + R.EXE)); obs["device"] = R.devfree(exe)[1]; log(obs["device"])
    for i, (k, g) in enumerate([("room", 0), ("room", 1), ("room", 1), ("room", 0), ("short", 1), ("short", 0), ("room", 0), ("room", 1), ("room", 1), ("room", 0)]):
        obs["runs"].append(run(exe, plan, files, k, g, C / ("g94_%d.log" % i))); a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    obs["judge"] = judge(obs["runs"]); a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8"); log("JUDGE", json.dumps(obs["judge"])); return 0


if __name__ == "__main__": sys.exit(main())
