#!/usr/bin/env python3
"""Confirmation-matrix bench driver (stdlib only; Linux / WSL / Windows / macOS).

One plan JSON = arms x rounds, arms rotated per round (round r starts at arm r mod n), fresh llama-server per launch.
Each launch runs the scenarios in order on one server:
  chat    3 turns: ~200-token first prompt, then short follow-ups, 128 generated tokens each (greedy)
  agent   4 turns with prefix reuse: ~11k, +3.6k, +6.4k, +2.5k prompt tokens, 384 generated tokens each (greedy)
Per turn: prompt tok/s, decode tok/s (server timings), n prompt / n predicted, sha1 of the generated text.
Per launch: load seconds, peak VRAM + GTT used (amdgpu sysfs, Linux only; 0 on Windows), peak RSS of the server (Linux /proc), engagement
lines (regexes from the plan) found in the server log.

plan = {"model": PATH, "mmproj": optional, "common": [args], "rounds": 5, "port": 18431, "ctx": 32768,
        "scenarios": ["chat", "agent"], "engage": {"name": "regex", ...},
        "arms": [{"name": "P0a", "bin": DIR, "args": [...], "env": {...}}, ...]}
Output: <out>/rows.jsonl (one row per launch), <out>/srv_<arm>_<round>.log (server logs, kept short).
usage: cmbench.py plan.json OUTDIR [--only ARM,ARM] [--rounds N]
"""
import hashlib, json, os, random, re, subprocess, sys, threading, time, urllib.request

WIN = os.name == "nt"


def words(seed, n_tok):
    """Deterministic code-like text of about n_tok tokens (about 4.2 chars per token)."""
    rnd = random.Random(seed)
    vocab = ("def class return import self value index buffer tensor layer expert cache prompt token decode result "
             "config device memory stream kernel batch offset length update check error state queue thread worker "
             "file path read write open close parse format string number list dict append extend sort filter map").split()
    out, chars = [], 0
    target = int(n_tok * 3.1 * float(os.environ.get("CM_SCALE", "1")))   # CM_SCALE < 1: smoke tests only
    i = 0
    while chars < target:
        i += 1
        f = "_".join(rnd.choice(vocab) for _ in range(2))
        line = "    def %s_%d(self, %s, %s):\n        return self.%s(%s) + %d\n" % (
            f, i, rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.randint(0, 9999))
        out.append(line); chars += len(line)
    return "".join(out)


def scenario_turns(name):
    if name == "chat":
        first = "You are a helpful assistant. Explain, step by step, how a hash map handles collisions, " \
                "compare open addressing with chaining, and give a short Python example. " + words(11, 120)
        return [(first, 128), ("Now make the example thread safe and explain the cost.", 128),
                ("Summarize the trade-offs in five bullet points.", 128)]
    if name == "agent":
        sys_p = "You are a coding agent. Read the repository files below and answer precisely.\n"
        return [(sys_p + "File a.py:\n" + words(21, 11000) + "\nTask: list the three functions most likely to be buggy and why.", 384),
                ("Tool output (grep results):\n" + words(22, 3600) + "\nNow propose a patch for the first one.", 384),
                ("File b.py:\n" + words(23, 6400) + "\nUpdate the patch so it also covers b.py.", 384),
                ("Test log:\n" + words(24, 2500) + "\nThe tests fail. Explain why and fix the patch.", 384)]
    raise SystemExit("unknown scenario " + name)


def post(port, path, body, timeout=1800):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def health(port):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def amd_vram_used_mib():
    """AMD (Linux sysfs): device VRAM + GTT in use, MiB, summed over amdgpu cards (gfx1151 allocates from GTT). 0 elsewhere."""
    import glob
    tot = 0
    for d in glob.glob("/sys/class/drm/card*/device"):
        for f in ("mem_info_vram_used", "mem_info_gtt_used"):
            try:
                with open(os.path.join(d, f)) as fh:
                    tot += int(fh.read().strip())
            except Exception:
                pass
    return tot >> 20


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True); self.pid = pid; self.stop = False; self.vram = 0; self.rss = 0
        self.faults = 0; self.minflt = 0; self.ws_last = 0; self.private = 0
    def run(self):
        while not self.stop:
            try:
                self.vram = max(self.vram, amd_vram_used_mib())
            except Exception:
                pass
            if WIN:
                try:
                    import ctypes
                    from ctypes import wintypes
                    class PMC(ctypes.Structure):
                        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                                    ("PeakPagefileUsage", ctypes.c_size_t)]
                    h = ctypes.windll.kernel32.OpenProcess(0x1000 | 0x0010, False, self.pid)
                    m = PMC(); m.cb = ctypes.sizeof(PMC)
                    if h and ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(m), m.cb):
                        self.rss = max(self.rss, m.PeakWorkingSetSize >> 20); self.ws_last = m.WorkingSetSize >> 20
                        self.faults = m.PageFaultCount; self.private = max(self.private, m.PeakPagefileUsage >> 20)
                    if h:
                        ctypes.windll.kernel32.CloseHandle(h)
                except Exception:
                    pass
            try:
                with open("/proc/%d/stat" % self.pid) as f:
                    st = f.read().rsplit(")", 1)[1].split()
                    self.minflt, self.faults = int(st[7]), int(st[9])
            except Exception:
                pass
            try:
                with open("/proc/%d/status" % self.pid) as f:
                    for l in f:
                        if l.startswith("VmRSS:"):
                            self.rss = max(self.rss, int(l.split()[1]) // 1024)
            except Exception:
                pass
            time.sleep(1.0)


def one_launch(plan, arm, rnd, outdir):
    port = plan.get("port", 18431)
    exe = os.path.join(arm["bin"], "llama-server.exe" if WIN else "llama-server")
    cmd = [exe, "-m", plan["model"], "--port", str(port), "--host", "127.0.0.1", "-c", str(plan.get("ctx", 32768)),
           "-np", "1", "-fa", "on", "--no-webui", "--metrics"] + plan.get("common", []) + arm.get("args", [])
    if plan.get("raw_args"):      # replayed planner argv: its own model / context / slots flags
        cmd = [exe] + arm.get("args", []) + ["--port", str(port), "--host", "127.0.0.1", "--no-webui", "--metrics"]
    if plan.get("mmproj"):
        cmd += ["--mmproj", plan["mmproj"]]
    env = dict(os.environ); env.update({k: str(v) for k, v in arm.get("env", {}).items()})
    if not WIN:
        env["LD_LIBRARY_PATH"] = arm["bin"] + ":" + env.get("LD_LIBRARY_PATH", "")
    log = os.path.join(outdir, "srv_%s_%d.log" % (arm["name"], rnd))
    row = {"arm": arm["name"], "round": rnd, "cmd": cmd, "env": arm.get("env", {}), "t0": time.time()}
    if health(port):    # a leftover server on the port would answer for this arm
        for _ in range(60):
            time.sleep(1)
            if not health(port):
                break
        else:
            row.update(error="port %d busy before launch" % port, rc=None, turns=[], vram_peak_mib=0, rss_peak_mib=0, engage={}, crash=False, load_s=0)
            return row
    lf = open(log, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    smp = Sampler(p.pid); smp.start()
    tp = None
    if WIN and plan.get("typeperf", True):
        try:
            tp = subprocess.Popen(["typeperf", r"\Memory\Pages Input/sec", r"\Memory\Available MBytes", "-si", "1"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except Exception:
            tp = None
    t = time.time(); ok = False
    while time.time() - t < plan.get("load_timeout", 900):
        if p.poll() is not None:
            break
        if health(port):
            ok = True; break
        time.sleep(0.5)
    row["load_s"] = round(time.time() - t, 2)
    turns = []
    if ok:
        try:
            for sc in plan.get("scenarios", ["chat", "agent"]):
                msgs = []
                for i, (u, n) in enumerate(scenario_turns(sc)):
                    msgs.append({"role": "user", "content": u})
                    t1 = time.time()
                    r = post(port, "/v1/chat/completions", {"messages": msgs, "max_tokens": n, "temperature": 0,
                                                             "top_k": 1, "seed": 1, "cache_prompt": True,
                                                             "chat_template_kwargs": {"enable_thinking": False}})
                    txt = r["choices"][0]["message"].get("content") or ""
                    tm = r.get("timings", {})
                    msgs.append({"role": "assistant", "content": txt})
                    turns.append({"sc": sc, "turn": i, "pp": tm.get("prompt_per_second"), "tg": tm.get("predicted_per_second"),
                                  "n_p": tm.get("prompt_n"), "n_g": tm.get("predicted_n"), "wall": round(time.time() - t1, 2),
                                  "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
                                  "sha": hashlib.sha1(txt.encode()).hexdigest()[:12]})
        except Exception as e:
            row["error"] = repr(e)[:300]
    else:
        row["error"] = "server did not come up (rc %s)" % p.poll()
    smp.stop = True
    if tp:
        tp.terminate()
        try:
            out_tp = tp.communicate(timeout=20)[0]
            vals = [l.strip().strip('"').split('","') for l in out_tp.splitlines() if l.startswith('"') and "/" in l[:12]]
            pin = [float(v[1]) for v in vals if len(v) > 2 and v[1].replace(".", "", 1).isdigit()]
            avl = [float(v[2]) for v in vals if len(v) > 2 and v[2].replace(".", "", 1).isdigit()]
            row["sys_pages_input"] = round(sum(pin)); row["sys_avail_min_mb"] = min(avl) if avl else None
        except Exception:
            pass
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill(); p.wait()
    lf.close()
    row["rc"] = p.returncode; row["turns"] = turns; row["vram_peak_mib"] = smp.vram; row["rss_peak_mib"] = smp.rss
    row["hard_faults"] = smp.faults if not WIN else None; row["page_faults"] = smp.faults if WIN else smp.minflt
    row["ws_end_mib"] = smp.ws_last; row["private_peak_mib"] = smp.private
    txt = open(log, encoding="utf-8", errors="replace").read()
    row["engage"] = {k: len(re.findall(v, txt)) for k, v in plan.get("engage", {}).items()}
    row["crash"] = bool(re.search(r"CUDA error|ROCm error|illegal memory|Segmentation|GGML_ASSERT|out of memory", txt))
    if not row.get("error") and not row["crash"] and not plan.get("keep_logs"):
        # keep the head and the engagement / memory lines only
        keep = txt.splitlines()[:40] + [l for l in txt.splitlines() if re.search(
            r"prefetch|moe.cache|moe_cache|pin|buffer size|fit|load_tensors|staging|expert", l, re.I)][:400]
        open(log, "w", encoding="utf-8").write("\n".join(keep) + "\n")
    return row


def main():
    plan = json.load(open(sys.argv[1], encoding="utf-8"))
    outdir = sys.argv[2]; os.makedirs(outdir, exist_ok=True)
    only = None; rounds = plan.get("rounds", 5)
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    if "--rounds" in sys.argv:
        rounds = int(sys.argv[sys.argv.index("--rounds") + 1])
    arms = [a for a in plan["arms"] if not only or a["name"] in only]
    bp = None
    if plan.get("ballast_free_mib"):   # hold the card so only this much VRAM stays free (ballast.py next to this script)
        bl = os.path.join(outdir, "ballast.log")
        bp = subprocess.Popen([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ballast.py"),
                               "--free-mib", str(plan["ballast_free_mib"])], stdout=open(bl, "w"), stderr=subprocess.STDOUT)
        for _ in range(180):
            if "BALLAST_READY" in open(bl).read() or bp.poll() is not None:
                break
            time.sleep(1)
        print("ballast:", open(bl).read().strip().splitlines()[-1:], flush=True)
        if "BALLAST_READY" not in open(bl).read():
            raise SystemExit("ballast failed")
    hp = None
    if plan.get("hog_free_gib"):
        hl = os.path.join(outdir, "hog.log")
        hp = subprocess.Popen([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hog.py"),
                               "--free-gib", str(plan["hog_free_gib"])], stdout=open(hl, "w"), stderr=subprocess.STDOUT)
        for _ in range(900):
            if "HOG_READY" in open(hl).read() or hp.poll() is not None:
                break
            time.sleep(1)
        print("hog:", open(hl).read().strip().splitlines()[-1:], flush=True)
        if "HOG_READY" not in open(hl).read():
            raise SystemExit("hog failed")
    # warm-up launch (page cache, driver), not counted
    if plan.get("warmup", True):
        w = one_launch(dict(plan, scenarios=["chat"]), arms[0], -1, outdir)
        print("warmup", arms[0]["name"], w.get("load_s"), w.get("error"), flush=True)
    with open(os.path.join(outdir, "rows.jsonl"), "a", encoding="utf-8") as out:
        for r in range(rounds):
            k = r % len(arms)
            order = arms[k:] + arms[:k]
            if r % 2:
                order = order[::-1]
            for a in order:
                row = one_launch(plan, a, r, outdir)
                out.write(json.dumps(row) + "\n"); out.flush()
                agg = {}
                for t in row["turns"]:
                    agg.setdefault(t["sc"], []).append(t)
                s = " ".join("%s pp %.0f tg %.1f" % (sc, sum(x["n_p"] or 0 for x in ts) / max(1e-9, sum((x["n_p"] or 0) / (x["pp"] or 1e9) for x in ts)),
                                                     sum(x["n_g"] or 0 for x in ts) / max(1e-9, sum((x["n_g"] or 0) / (x["tg"] or 1e9) for x in ts)))
                             for sc, ts in agg.items())
                print("r%d %-10s load %.1fs vram %d rss %d flt %s %s %s %s" % (r, a["name"], row["load_s"], row["vram_peak_mib"],
                      row["rss_peak_mib"], row.get("hard_faults") if not WIN else row.get("sys_pages_input"), s, row["engage"], row.get("error", "")), flush=True)
    if bp:
        bp.terminate()
    if hp:
        hp.terminate()
    print("CMBENCH DONE", flush=True)


if __name__ == "__main__":
    main()
