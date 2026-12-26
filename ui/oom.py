"""Who dies when a tool of Studio fills an 8 GB box? main against main with the mark. python oom.py TREE HOME OUT STATE BUDGET_MIN"""
import json, os, random, threading, re, signal, socket, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import memory_box
TREE, HOME, OUT = map(Path, sys.argv[1:4]); STATE = sys.argv[4]; END = time.time() + 60 * float(sys.argv[5]); N = int(os.environ.get("OOM_N", 20)); MODE = os.environ.get("OOM_MODE", "auto")
OUT.mkdir(parents=True, exist_ok=True); ROWS = open(OUT / "rows.jsonl", "a"); BASE = subprocess.check_output(["git", "-C", TREE, "rev-parse", "HEAD"], text=True).strip()
ADJ = os.environ.get("OOM_ADJ", ""); BOX = None if ADJ else memory_box.find(OUT.parent.parent); LIM = 8 << 30; PASSWORD = "Oom-test-1234"
print("box", BOX, "base", BASE, flush=True)
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
def port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p
def http(url, body=None, tok=None, timeout=60):
    r = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": f"Bearer {tok}"} if tok else {})})
    with urllib.request.urlopen(r, timeout=timeout) as f: d = f.read()
    return json.loads(d) if d else None
def rss(pid):
    try: return int(re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())[1]) // 1024
    except (OSError, TypeError): return 0
def alive(pid):
    try: return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError: return False
def klog(since):
    r = subprocess.run([*(["sudo", "-n"] if os.environ.get("OOM_SUDO") else []), "journalctl", "-k", "--no-pager", "-o", "short-unix", "--since", f"@{int(since)}"], capture_output=True, text=True)
    return [l for l in (r.stdout.splitlines() or [r.stderr.strip()[:200]]) if re.search(r"Killed process|oom-kill:|oom_reaper|ermission|not seeing", l)]


class Studio:
    def __init__(s, arm):
        s.arm = arm; subprocess.run(["git", "-C", TREE, "checkout", "-q", "--force", "--detach", os.environ["OOM_MARK" if arm == "mark" else "OOM_MAIN"]], check=True)
        for f in HOME.glob("studio.db*"): f.unlink()
        s.port, s.ctl = port(), port(); s.base = f"http://127.0.0.1:{s.port}"
        env = {**{k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}, "UNSLOTH_STUDIO_HOME": str(HOME), "PYTHONPATH": "", "OOM_PORT": str(s.ctl)}
        s.log = open(OUT / f"studio_{arm}.log", "a")
        s.name = f"ws49-oom-{s.port}"
        if ADJ:
            few = {k: v for k, v in env.items() if k in ("PATH", "HOME", "HF_HOME", "TMPDIR", "LANG", "HSA_OVERRIDE_GFX_VERSION", "PYTHONPATH", "OOM_PORT", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL") or k.startswith("UNSLOTH_")}
            box = memory_box.docker("8g", s.name, few, OUT.parent.parent, TREE); box = [*box[:2], "--oom-score-adj", ADJ, *box[2:]]
        else: box = BOX("8g", s.name, env, OUT.parent.parent, TREE)
        s.p = subprocess.Popen([*box, str(HOME / "unsloth_studio/bin/python"), str(Path(__file__).with_name("wrap.py")), "studio", "-p", str(s.port)], stdout=s.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        for _ in range(240):
            try: http(s.base + "/api/health", timeout=3); break
            except Exception:
                if s.p.poll() is not None: raise RuntimeError("Studio did not start")
                time.sleep(.5)
        s.pid = int(subprocess.check_output(["docker", "inspect", "-f", "{{.State.Pid}}", s.name], text=True)) if ADJ else s.p.pid
        s.cg = Path("/sys/fs/cgroup" + Path(f"/proc/{s.pid}/cgroup").read_text().strip().split("::", 1)[1])
        b = HOME / "auth/.bootstrap_password"
        if b.exists():
            old = b.read_text().strip(); t = http(s.base + "/api/auth/login", {"username": "unsloth", "password": old})
            t = http(s.base + "/api/auth/change-password", {"current_password": old, "new_password": PASSWORD}, t["access_token"])
        else: t = http(s.base + "/api/auth/login", {"username": "unsloth", "password": PASSWORD})
        s.tok = t["access_token"]
        http(s.base + "/api/inference/load", {"model_path": "unsloth/Qwen3.5-4B-GGUF", "gguf_variant": "UD-Q4_K_XL", "max_seq_length": 8192, "load_in_4bit": False}, s.tok, 900)
        for _ in range(600):
            st = http(s.base + "/api/inference/status", tok=s.tok)
            if st.get("active_model") and not st.get("loading"): break
            time.sleep(1)
        s.llama = s.find()
        if STATE == "grown": s.grow()
        log(arm, "up, base", Path(f"/proc/{s.pid}/oom_score_adj").read_text().strip(), Path(f"/proc/{s.llama}/oom_score_adj").read_text().strip(), "studio", s.pid, rss(s.pid), "MB, model server", s.llama, rss(s.llama), "MB, box", s.used() >> 20, "MB")
    def find(s):
        for p in s.cg.joinpath("cgroup.procs").read_text().split():
            try:
                if "llama-server" in Path(f"/proc/{p}/cmdline").read_bytes().split(b"\0")[0].decode(): return int(p)
            except OSError: pass
        return 0
    def used(s):  # what the kernel cannot drop
        m = dict(l.split() for l in s.cg.joinpath("memory.stat").read_text().splitlines()); return sum(int(m.get(k, 0)) for k in ("anon", "shmem", "kernel", "unevictable")) 
    def grow(s):
        """A long session: the model server keeps old prompts in memory."""
        last = 0
        for k in range(150):
            w = " ".join(f"Item {random.randrange(10**6)} of list {k} costs {random.randrange(900)}." for _ in range(30))
            try: http(s.base + "/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": w + " Which is the dearest?"}], "max_tokens": 4, "stream": False}, s.tok, 120)
            except Exception as e: log("grow", k, repr(e)[:200], getattr(e, "read", lambda: b"")()[:300]); break
            now = rss(s.llama)
            if k % 25 == 0: log("grow", k, now, "MB, box", s.used() >> 20)
            if s.used() > (LIM * 6) // 10: break
            last = now
    def events(s):
        try: return dict((k, int(v)) for k, v in (l.split() for l in s.cg.joinpath("memory.events").read_text().splitlines()))
        except OSError: return {}
    def stop(s):
        if ADJ: subprocess.run(["docker", "rm", "-f", s.name], capture_output=True)
        for g in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(s.p.pid, g)
            except OSError: pass
            try: s.p.wait(20); break
            except subprocess.TimeoutExpired: pass
        if not ADJ: subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", f"{s.name}.scope"], capture_output=True)
        time.sleep(1)


PACK = json.loads(Path(__file__).with_name("pack.json").read_text())
def put(f, text): return f"cat > {f} <<'EOF'\n{text}\nEOF\n"
BIG = "orders = []\nfor n in range(20_000_000):\n    orders.append(bytes(4000))\nprint('ok')"
EDGE = "import sys, time\nroom, end = float(sys.argv[1]), float(sys.argv[2])\nt, x = time.time(), []\nwhile True:\n    want = room * (time.time() - t) / end\n    while len(x) * 1048576 < want: x.append(b'1' * 1048576)\n    time.sleep(0.002)"
PART = "import sys, time\nx = []\nfor n in range(int(sys.argv[1])):\n    x.append(b'1' * 1048576)\n    time.sleep(0.001)\ntime.sleep(6)\nprint('part done')"
def cases(room):
    mb = room >> 20
    return {"one big program": ("terminal", {"command": put("orders.py", BIG) + "python3 orders.py"}),
            "timeout, the module of d40": ("terminal", {"command": put("pack.py", PACK["pack.py"]) + put("test_pack.py", PACK["test_pack.py"]) + 'timeout 5 python3 test_pack.py 2>&1; echo "Exit: $?"'}),
            "timeout, full as it ends": ("terminal", {"command": put("fill.py", EDGE) + f'timeout 5 python3 fill.py {room} {random.uniform(4.7, 5.15):.3f} 2>&1; echo "Exit: $?"'}),
            "12 programs": ("terminal", {"command": put("part.py", PART) + f"for i in $(seq 12); do python3 part.py {int(mb * 1.4 / 12)} & done; wait"}),
            "python tool, pool of 12": ("python", {"code": f"import multiprocessing as m, time\ndef load(k):\n    x = [b'1' * 1048576 for _ in range({int(mb * 1.4 / 12)})]\n    time.sleep(5)\n    return len(x)\nif __name__ == '__main__':\n    p = [m.Process(target=load, args=(k,)) for k in range(12)]\n    [q.start() for q in p]; [q.join() for q in p]\n    print([q.exitcode for q in p])"}),
            "fits (must live)": ("terminal", {"command": put("part.py", PART) + f"for i in 1 2 3 4; do python3 part.py {int(mb * .75 / 4)} & done; wait"})}


def trial(s, case):
    room = max(LIM - s.used(), 200 << 20); name, args = cases(room)[case]; e0, t0, L = s.events(), time.time(), s.llama
    r = {"state": STATE, "arm": s.arm, "case": case, "room_mb": room >> 20, "base_adj": ADJ or "runner", "studio_mb": rss(s.pid), "llama_mb": rss(L), "studio_pid": s.pid, "llama_pid": L}
    old = set(s.cg.joinpath("cgroup.procs").read_text().split()); r["seen"] = []; done = threading.Event()
    def look():  # the tool's programs and their mark
        while not done.wait(.4 if not r["seen"] else .5):
            c = {}
            try:
                for p in set(s.cg.joinpath("cgroup.procs").read_text().split()) - old:
                    try: a = Path(f"/proc/{p}/oom_score_adj").read_text().strip(); c[a] = c.get(a, 0) + 1
                    except OSError: pass
            except OSError: return
            r["seen"].append(c)
    w = threading.Thread(target=look, daemon=True); w.start()
    try: a = http(f"http://127.0.0.1:{s.ctl}", {"name": name, "args": args, "mode": MODE}, timeout=150); out = a["out"]; r["backend"] = a["backend"]
    except Exception as e: out = None; r["call"] = repr(e)[:160]
    r["seconds"] = round(time.time() - t0, 2); done.set(); time.sleep(1)
    r["studio_alive"] = s.p.poll() is None and alive(s.pid); r["studio_exit"] = s.p.poll(); r["llama_alive"] = alive(L)
    if r["studio_alive"]:
        try: http(s.base + "/api/health", timeout=10)
        except Exception as e: r["health"] = repr(e)[:120]
    e1 = s.events(); r["oom_kill"] = e1.get("oom_kill", 0) - e0.get("oom_kill", 0) if e1 else None
    r["kernel"] = [l.split("kernel: ", 1)[-1][:230] for l in klog(t0) if "Killed process" in l or "ermission" in l or "not seeing" in l]
    r["killed_pids"] = [int(x) for l in r["kernel"] for x in re.findall(r"Killed process (\d+)", l)]
    r["kernel_took_studio"], r["kernel_took_llama"] = s.pid in r["killed_pids"], L in r["killed_pids"]; r["out"] = None if out is None else out[:300]
    r["tool_ok"] = bool(out) and (out.count("part done") == 4 if case.startswith("fits") else None)
    ROWS.write(json.dumps(r) + "\n"); ROWS.flush()
    log(s.arm, "|", case, "| studio", r["studio_alive"], r["studio_exit"], "| model server", r["llama_alive"], "| kernel took", len(r["killed_pids"]), "studio" if r["kernel_took_studio"] else "", "model server" if r["kernel_took_llama"] else "", "| s", r["seconds"], "| marks", r["seen"][:2], r.get("backend"), "| MB", r["studio_mb"], r["llama_mb"], r["room_mb"], "|", repr((out or r.get("call"))[:90]))
    return r["studio_alive"] and r["llama_alive"] and "health" not in r


b = Studio("mark"); print("MARKS", json.dumps(http(f"http://127.0.0.1:{b.ctl}", {"marks": MODE}, timeout=1500)), flush=True); b.stop()
ONLY = os.environ.get("OOM_CASES")
for case in (ONLY.split("|") if ONLY else cases(1 << 30)):
    for arm in ("main", "mark"):
        s = None; bad = 0; k = 0
        while k < N and time.time() < END:
            try:
                s = s or Studio(arm)
                if not trial(s, case): s.stop(); s = None
                k += 1
            except Exception as e:
                log("ERR", arm, case, repr(e)[:300]); bad += 1
                if s: s.stop()
                s = None
                if bad > 3: break
        if s: s.stop()
import collections
c = collections.defaultdict(collections.Counter)
for l in open(OUT / "rows.jsonl"):
    r = json.loads(l); d = c[(r["case"], r["arm"])]; d["runs"] += 1
    for x in r["seen"]:
        for m, k in x.items(): d["programs with " + m] += k
    d["backend " + str(r.get("backend"))] += 1
    for k in ("studio_alive", "llama_alive", "kernel_took_studio", "kernel_took_llama", "tool_ok"): d[k] += bool(r[k])
for k, v in c.items(): print("SUMMARY", STATE, "base", ADJ or "runner", "|", *k, dict(v), flush=True)
