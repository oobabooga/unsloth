#!/usr/bin/env python3
"""ctxck.py: --ctx-checkpoints 0 vs on, multi-turn agentic chat on llama-server (stdlib only; Windows / Linux / macOS).

usage: python ctxck.py --plan PLAN.json --bin DIR --text WIKI.txt --out OUTDIR [--only REGEX] [--reps N] [--vars K=V ...]
PLAN = {"reps": 3, "turns": 5, "first_chars": 28000, "max_tokens": 200,
        "configs": [{"name": "q4_mtp1", "args": ["-m", "{Q4}", ...]}],
        "arms": {"ck0": ["--cache-ram", "0", "--ctx-checkpoints", "0"], "ck12": [...]}}
{K} placeholders in args come from --vars K=V. Each launch = one config x one arm x one rep (arm order alternates per rep).
Per turn: prompt_n (tokens processed), prompt tok/s, TTFT (stream, client side), decode tok/s, predicted_n, draft accept,
server CPU seconds / wall (cores busy), peak and end RSS / private MiB, checkpoint log events in that turn's log slice.
A server that dies or drops the connection = crash row with rc (0xC0000005 = 3221225477) and the log tail.
Rows: OUT/res.jsonl (one per launch), logs OUT/logs/<launch>.txt; 'CK ...' summary lines on stdout.
"""
import argparse, http.client, json, os, re, socket, subprocess, sys, threading, time

IS_WIN = os.name == "nt"
PORT = int(os.environ.get("CK_PORT", "18531"))

if IS_WIN:
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE


def log(*a):
    print("[%s]" % time.strftime("%H:%M:%S"), *a, flush=True)


def proc_stats(pid):
    """(cpu_seconds, rss_mib, private_mib) of one process; None on failure."""
    try:
        if IS_WIN:
            h = _k32.OpenProcess(0x1000 | 0x0010 | 0x0400, False, pid)
            if not h:
                return None
            c = PMC(); c.cb = ctypes.sizeof(PMC)
            _psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
            ft = [wintypes.FILETIME() for _ in range(4)]
            _k32.GetProcessTimes(h, *[ctypes.byref(f) for f in ft])
            _k32.CloseHandle(h)
            k = (ft[2].dwHighDateTime << 32 | ft[2].dwLowDateTime) + (ft[3].dwHighDateTime << 32 | ft[3].dwLowDateTime)
            return k / 1e7, c.WorkingSetSize / 2**20, c.PrivateUsage / 2**20
        if sys.platform.startswith("linux"):
            with open("/proc/%d/stat" % pid) as f:
                s = f.read().rsplit(")", 1)[1].split()
            cpu = (int(s[11]) + int(s[12])) / os.sysconf("SC_CLK_TCK")
            rss = priv = None
            with open("/proc/%d/status" % pid) as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) / 1024
                    elif line.startswith("RssAnon:"):
                        priv = int(line.split()[1]) / 1024
            return cpu, rss, priv
        out = subprocess.run(["ps", "-o", "time=,rss=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
        t = out[0].replace("-", ":").split(":")
        sec = 0.0
        for x in t:
            sec = sec * 60 + float(x)
        return sec, int(out[1]) / 1024, None
    except Exception:
        return None


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.stop_ev, self.peak_rss, self.peak_priv = pid, threading.Event(), 0.0, 0.0

    def run(self):
        while not self.stop_ev.is_set():
            st = proc_stats(self.pid)
            if st:
                self.peak_rss = max(self.peak_rss, st[1] or 0)
                self.peak_priv = max(self.peak_priv, st[2] or 0)
            self.stop_ev.wait(0.25)


def health(timeout_s, proc):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
            c.request("GET", "/health")
            r = c.getresponse(); r.read()
            if r.status == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def chat(messages, max_tokens, timeout=900, raw=None, thinking=False):
    """Streamed chat (or raw /completion when raw is a prompt string: byte-exact append replay); dict(ttft, wall, content, timings)."""
    if raw is not None:
        body = json.dumps({"prompt": raw, "n_predict": max_tokens, "temperature": 0, "seed": 1, "stream": True, "cache_prompt": True}).encode()
        path = "/completion"
    else:
        body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 1, "stream": True,
                           "chat_template_kwargs": {"enable_thinking": bool(thinking)}, "cache_prompt": True}).encode()
        path = "/v1/chat/completions"
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    t0 = time.time()
    c.request("POST", path, body, {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError("http %d %s" % (r.status, r.read()[:300]))
    ttft, parts, tim, rparts = None, [], None, []
    buf = b""
    while True:
        ch = r.read1(65536) if hasattr(r, "read1") else r.read(1)
        if not ch:
            break
        buf += ch
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                continue
            j = json.loads(d)
            if "timings" in j:
                tim = j["timings"]
            if raw is not None and j.get("content"):
                if ttft is None:
                    ttft = time.time() - t0
                parts.append(j["content"])
            for chc in j.get("choices") or []:
                de = chc.get("delta") or {}
                txt = (de.get("content") or "") + (de.get("reasoning_content") or "")
                if txt:
                    if ttft is None:
                        ttft = time.time() - t0
                    parts.append(de.get("content") or "")
                    rparts.append(de.get("reasoning_content") or "")
    return {"ttft": ttft, "wall": time.time() - t0, "content": "".join(parts), "reasoning": "".join(rparts), "timings": tim or {}}


EV = {"ck_created": r"created context checkpoint", "ck_restored": r"restored context checkpoint",
      "ck_erased": r"eras\w+ (old|invalidated)? ?context checkpoint", "full_reproc": r"forcing full prompt re-processing",
      "ck_invalid": r"invalidat"}


def count_events(text):
    return {k: len(re.findall(p, text, re.I)) for k, p in EV.items()}


def build_turns(text, n_turns, first_chars):
    first = ("You are a coding agent working in a repository. Below is the project's design document. Read it; "
             "I will then send tool outputs one at a time.\n\n<document>\n" + text[:first_chars] +
             "\n</document>\n\nStart by listing, in at most five bullet points, the main topics of the document.")
    out = [first]
    off = first_chars + 1000
    for i in range(1, n_turns):
        chunk = text[off:off + 700]
        off += 5000
        out.append("<tool_output name=\"read_file\" call=%d>\n%s\n</tool_output>\nTool call %d returned the above. "
                   "In three short bullet points, say what is new compared to the document and what you would do next." % (i, chunk, i))
    return out


def run_launch(name, server, args, env, turns, max_tokens, logdir, load_s, replay="chat", thinking=False):
    os.makedirs(logdir, exist_ok=True)
    lp = os.path.join(logdir, name + ".txt")
    logf = open(lp, "wb")
    cmd = [server] + args + ["--host", "127.0.0.1", "--port", str(PORT)]
    kw = {"creationflags": 0x00000200} if IS_WIN else {"start_new_session": True}
    for _ in range(60):  # a leftover server on the port would answer for this launch
        try:
            socket.create_connection(("127.0.0.1", PORT), 1).close()
            time.sleep(2)
        except OSError:
            break
    else:
        return {"name": name, "cmd": " ".join(cmd), "turns": [], "crashed": False, "load_failed": True, "err": "port %d busy" % PORT}
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, **kw)
    row = {"name": name, "cmd": " ".join(cmd), "pid": p.pid, "turns": [], "crashed": False}

    def read_log():
        logf.flush()
        with open(lp, "rb") as f:
            return f.read().decode("utf-8", "replace")

    try:
        ok = health(load_s, p)
        row["load_s"] = round(time.time() - t0, 1)
        if not ok:
            row.update(crashed=p.poll() is not None, load_failed=True, rc=p.poll(), tail=read_log()[-3000:])
            return row
        st0 = proc_stats(p.pid)
        row["rss_after_load_mib"] = st0 and round(st0[1] or 0)
        msgs = []
        for i, u in enumerate(turns):
            msgs.append({"role": "user", "content": u})
            rawp = None
            if replay == "raw":  # ChatML, the generated text appended verbatim: the next prompt extends the cache exactly
                row.setdefault("_raw", "")
                row["_raw"] += "<|im_start|>user\n" + u + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                rawp = row["_raw"]
            before = len(read_log())
            st_a = proc_stats(p.pid)
            smp = Sampler(p.pid); smp.start()
            tw = time.time()
            try:
                res = chat(msgs, max_tokens, raw=rawp, thinking=thinking)
                err = None
            except Exception as ex:  # crash or dropped connection
                res, err = None, repr(ex)[:300]
            wall = time.time() - tw
            smp.stop_ev.set(); smp.join()
            time.sleep(0.3)
            st_b = proc_stats(p.pid)
            sl = read_log()[before:]
            t = {"turn": i + 1, "wall_s": round(wall, 3), "ev": count_events(sl),
                 "peak_rss_mib": round(smp.peak_rss), "peak_priv_mib": round(smp.peak_priv)}
            if st_a and st_b:
                t["cpu_s"] = round(st_b[0] - st_a[0], 2)
                t["cores"] = round((st_b[0] - st_a[0]) / max(wall, 1e-3), 2)
                t["rss_mib"] = round(st_b[1] or 0)
                t["priv_mib"] = st_b[2] and round(st_b[2])
            if res is None or p.poll() is not None:
                time.sleep(2)
                row.update(crashed=True, crash_turn=i + 1, err=err, rc=p.poll(), tail=read_log()[-4000:])
                t["err"] = err
                row["turns"].append(t)
                break
            tm = res["timings"]
            t.update(prompt_n=tm.get("prompt_n"), cache_n=tm.get("cache_n"), prompt_tps=tm.get("prompt_per_second") and round(tm["prompt_per_second"], 1),
                     prompt_ms=tm.get("prompt_ms") and round(tm["prompt_ms"]), ttft_s=res["ttft"] and round(res["ttft"], 3),
                     predicted_n=tm.get("predicted_n"), tg=tm.get("predicted_per_second") and round(tm["predicted_per_second"], 2),
                     draft_n=tm.get("draft_n"), draft_acc=tm.get("draft_n_accepted"))
            if not tm:
                t["no_timings"] = True
            row["turns"].append(t)
            am = {"role": "assistant", "content": res["content"]}
            if replay == "chat_reasoning" and res.get("reasoning"):
                am["reasoning_content"] = res["reasoning"]
            t["reasoning_chars"] = len(res.get("reasoning") or "")
            msgs.append(am)
            if replay == "raw":
                row["_raw"] += res["content"] + "<|im_end|>\n"
        row.pop("_raw", None)
        full = read_log()
        row["ev_total"] = count_events(full)
        row["ck_lines"] = [l[:200] for l in full.splitlines() if re.search(r"checkpoint|re-processing|n_ctx_slot|spec|offloaded|model buffer size|fit", l, re.I)][:60]
        row["build"] = next((l.strip()[:160] for l in full.splitlines() if "build" in l.lower() and ("commit" in l.lower() or ": " in l)), None)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(30)
            except Exception:
                p.kill(); p.wait(30)
        row.setdefault("rc", p.returncode)
        logf.close()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--reps", type=int, default=0)
    ap.add_argument("--vars", nargs="*", default=[])
    ap.add_argument("--load-s", type=int, default=1800)
    ns = ap.parse_args()
    plan = json.load(open(ns.plan, encoding="utf-8"))
    vars_ = dict(v.split("=", 1) for v in ns.vars)
    server = os.path.join(ns.bin, "llama-server" + (".exe" if IS_WIN else ""))
    env = dict(os.environ)
    if IS_WIN:
        env["PATH"] = ns.bin + ";" + env.get("PATH", "")
    else:
        env["LD_LIBRARY_PATH"] = ns.bin + ":" + env.get("LD_LIBRARY_PATH", "")
    for k in list(env):
        if k.startswith("LLAMA_ARG_"):
            env.pop(k)
    os.makedirs(ns.out, exist_ok=True)
    ver = subprocess.run([server, "--version"], capture_output=True, text=True, env=env, timeout=120)
    log("CK version", (ver.stdout + ver.stderr).strip().replace("\n", " | ")[-400:])
    text = open(ns.text, encoding="utf-8", errors="replace").read()
    turns = build_turns(text, plan.get("turns", 5), plan.get("first_chars", 28000))
    reps = ns.reps or plan.get("reps", 3)
    arms = list(plan["arms"].items())
    for rep in range(reps):
        for cfg in plan["configs"]:
            ca = [x for x in arms if x[0] in cfg.get("arms", plan["arms"])]
            order = ca if rep % 2 == 0 else ca[::-1]
            for an, aflags in order:
                name = "%s__%s__r%d" % (cfg["name"], an, rep)
                if ns.only and not re.search(ns.only, name):
                    continue
                args = [a.format(**vars_) for a in cfg["args"]] + list(aflags)
                e = dict(env); e.update(cfg.get("env", {}))
                log("CK launch", name)
                row = run_launch(name, server, args, e, turns, cfg.get("max_tokens", plan.get("max_tokens", 200)), os.path.join(ns.out, "logs"), ns.load_s, cfg.get("replay", "chat"), cfg.get("thinking", False))
                row.update(cfg=cfg["name"], arm=an, rep=rep)
                with open(os.path.join(ns.out, "res.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                for t in row["turns"]:
                    log("CK turn %s t%d prompt_n=%s ttft=%s tg=%s cores=%s rss=%s peak_rss=%s ev=%s%s" % (
                        name, t["turn"], t.get("prompt_n"), t.get("ttft_s"), t.get("tg"), t.get("cores"), t.get("rss_mib"),
                        t.get("peak_rss_mib"), json.dumps(t["ev"], separators=(",", ":")), " ERR " + t["err"] if t.get("err") else ""))
                log("CK result %s crashed=%s rc=%s load_s=%s" % (name, row["crashed"], row.get("rc"), row.get("load_s")))
                if row["crashed"]:
                    log("CK crash tail %s:\n%s" % (name, (row.get("tail") or "")[-1500:]))
                time.sleep(3)


if __name__ == "__main__":
    main()
