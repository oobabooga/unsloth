#!/usr/bin/env python3
"""h8bench.py: round-8 head-to-head bench for hosts outside the Linux Vast boxes (Windows, macOS, Linux gfx1151). Stdlib only.
Scenarios, prompts and request bodies are qbench.py's (the Linux h2h harness, imported from this folder); this file adds a
cross-platform launcher (process tree kill, per-platform memory probe) and the plan builder. Run with `python -X utf8`.

  h8bench.py plan CFG.json PLAN.json      build arms (reads each binary's --help: unsupported optional flags are dropped and logged)
  h8bench.py run PLAN.json OUTDIR [--only a,b] [--rounds N] [--groups q4,iq4]
  summary: python summ.py OUTDIR/<group> <ref arm>   (median [min-max]; A/A line; acceptance)

CFG keys: ctx, rounds, scens, mem (nvidia | amdgpu | mac), idle_mib, bins {a: r8, r: r7.3, p: r6, u: upstream} (folders holding
llama-server), path_extra {b: dir} (Windows DLL folders), models {q4: shard1, iq4: shard1}, df (DFlash drafter),
studio {q4: {st: capture.json, stdf: capture.json}, iq4: {...}} (studio_argv_real.py output), groups {q4: [arms], iq4: [arms]},
ext {NAME: arm dict} (competitors: cmd, cwd, port, health, health_key, ready_s, env, files, extra_body), threads_u (optional -t for u).
Arm names b_t[_aa]: t = m0 (plain) | mtp2 | mtp3 (draft-mtp n) | st (Studio's Auto launch) | stdf (Studio's DFlash launch) |
df5a (DFlash n5 + --spec-draft-adaptive, round 7's Studio launch)."""
import json, os, re, signal, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qbench  # noqa: E402

WIN = os.name == "nt"
MAC = sys.platform == "darwin"
EXE = ".exe" if WIN else ""
EX = {"chat_template_kwargs": {"enable_thinking": False}}
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
# flags that may be absent from an older or upstream build: dropped (with their value count) when --help does not list them
OPTIONAL = {"--spec-draft-sampling": 1, "--spec-draft-adaptive": 0, "--spec-draft-n-ubatch": 1, "--video-fps": 1,
            "--video-timestamp-interval": 1, "--load-mode": 1, "--lazy-mode": 1, "--cache-ram": 1, "--fit-target": 1, "--fit-ctx": 1,
            "--moe-cache-mib": 1, "--ctx-checkpoints": 1, "--kv-unified": 0, "--verbosity": 1, "--metrics": 0, "--reasoning": 1,
            "--chat-template-kwargs": 1, "--fit": 1, "--no-context-shift": 0, "--spec-ngram-mod-n-match": 1,
            "--spec-ngram-mod-n-min": 1, "--spec-ngram-mod-n-max": 1}
# Studio-local or harness-owned flags removed from a captured Studio argv (the harness sets model, port, -np 1, -fa on, -c, --jinja)
DROP = {"-m": 1, "--model": 1, "--port": 1, "--parallel": 1, "-np": 1, "--flash-attn": 1, "-fa": 1, "-c": 1, "--ctx-size": 1,
        "--jinja": 0, "--alias": 1, "--slot-save-path": 1, "--api-key-file": 1, "--api-key": 1, "--video-ffmpeg-dir": 1,
        "--mmproj": 1, "--host": 1}


def split_capture(path):
    """Captured Studio argv -> extra args (drafter path replaced by @DF@), dropped Studio-local flags removed."""
    a = json.load(open(path, encoding="utf-8"))["argv"][1:]
    out, i = [], 0
    while i < len(a):
        f = a[i]
        nxt = a[i + 1] if i + 1 < len(a) else None
        takes = nxt is not None and (not nxt.startswith("-") or re.fullmatch(r"-\d+(\.\d+)?", nxt) is not None)
        n = DROP.get(f, 1 if takes else 0)
        if f in DROP:
            n = DROP[f]
        vals = a[i + 1:i + 1 + n]
        if f == "--model-draft":
            vals = ["@DF@"]
        if f not in DROP:
            out += [f] + vals
        i += 1 + n
    return out


def bin_env(cfg, b):
    d = cfg["bins"][b]
    env = {}
    if WIN:
        env["PATH"] = os.pathsep.join([d] + ([cfg["path_extra"][b]] if cfg.get("path_extra", {}).get(b) else []) + [os.environ.get("PATH", "")])
    elif not MAC:
        env["LD_LIBRARY_PATH"] = d + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
    env.update(cfg.get("bin_env", {}).get(b, {}))
    return env


def help_flags(cfg, b, cache={}):
    if b not in cache:
        e = dict(os.environ); e.update(bin_env(cfg, b))
        r = subprocess.run([os.path.join(cfg["bins"][b], "llama-server" + EXE), "--help"], capture_output=True, text=True, env=e,
                           timeout=300, encoding="utf-8", errors="replace")
        cache[b] = set(re.findall(r"(?<![\w-])(--?[A-Za-z0-9][\w-]*)", r.stdout + r.stderr))
        if len(cache[b]) < 30:
            print("WARNING: --help of %s gave %d flags (rc %s): %s" % (b, len(cache[b]), r.returncode, (r.stdout + r.stderr)[-400:]), flush=True)
    return cache[b]


def filt(args, flags):
    out, dropped, i = [], [], 0
    while i < len(args):
        f = args[i]
        if f in OPTIONAL and f not in flags:
            dropped.append(" ".join(args[i:i + 1 + OPTIONAL[f]])); i += 1 + OPTIONAL[f]; continue
        out.append(f); i += 1
    return out, dropped


def strata_arm(x, nm):
    """Strata engine started directly from a copy of its launch JSON (as the Linux h2h mkplan.py does):
    S_def = its launch default; S_m0 = fp16 KV, MTP off, no suffix / lookup drafting; S_fp16 = default with fp16 KV."""
    c = json.load(open(x["launch_json"], encoding="utf-8"))
    a = c.get("args")
    v = x.get("variant", "S_def")
    if v != "S_def":
        if a is None:
            sys.exit("strata launch json has no args: %s" % list(c))
        if "--kv" in a:
            a[a.index("--kv") + 1] = "fp16"
        else:
            a += ["--kv", "fp16"]
        if v == "S_m0":
            c["qwen4_mtp_mode"] = "off"; c.pop("qwen4_mtp", None); a += ["--suffix-draft", "0", "--lookup-max-t", "0"]
    os.makedirs(x["cfg_dir"], exist_ok=True)
    c["log"] = os.path.join(x["cfg_dir"], "strata_%s.engine.log" % nm)
    p = os.path.join(x["cfg_dir"], "cfg_%s.json" % nm)
    json.dump(c, open(p, "w", encoding="utf-8"), indent=1)
    return {"cmd": [x["python"], "-m", "serve.server", "--engine", "strata", "--config", p, "--host", "127.0.0.1", "--port", str(x.get("port", 8080)),
                    "--parallel", "1"], "cwd": x["terminal"], "port": int(x.get("port", 8080)), "health_key": "loaded",
            "ready_s": 1200, "env": x.get("env", {}), "files": x.get("files", [])}


def plan(cfg_path, out_path):
    c = json.load(open(cfg_path, encoding="utf-8"))
    ctx = str(c.get("ctx", 65536))
    groups = []
    for g, names in c["groups"].items():
        model = c["models"][g]
        files = [model, model.replace("00001-of", "00002-of")] if "00001-of" in model else [model]
        arms = []
        for nm in names:
            if nm in c.get("ext", {}):
                x = dict(c["ext"][nm])
                if x.get("type") == "strata":
                    x = strata_arm(x, nm)
                x["env"] = {k: str(v).replace("{PATH}", os.environ.get("PATH", "")) for k, v in (x.get("env") or {}).items()}
                arms.append(dict(x, name=nm, files=x.get("files", []), extra_body=x.get("extra_body", EX)))
                continue
            base = nm[:-3] if nm.endswith("_aa") else nm
            b, t = base.split("_", 1)
            if b not in c["bins"]:
                print("skip %s: no bin %s" % (nm, b)); continue
            args = [os.path.join(c["bins"][b], "llama-server" + EXE), "-m", model, "-c", ctx, "-np", "1", "-fa", "on", "--jinja",
                    "--host", "127.0.0.1", "--port", "18431"]
            fw = list(files)
            if t == "m0sm":
                args += ["-sm", "layer"]
            if t in ("mtp2", "mtp3"):
                args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", t[-1]]
            elif t == "df5a":
                args += ["--model-draft", c["df"], "--spec-type", "draft-dflash", "--spec-draft-n-max", "5", "--spec-draft-adaptive"]; fw.append(c["df"])
            elif t in ("st", "stdf"):
                cap = c.get("studio", {}).get(g, {}).get(t)
                if not cap or not os.path.exists(cap):
                    print("skip %s: no Studio capture for %s/%s" % (nm, g, t)); continue
                ex = split_capture(cap)
                if "@DF@" in ex:
                    ex = [c["df"] if x == "@DF@" else x for x in ex]; fw.append(c["df"])
                args += ex
            elif t not in ("m0", "m0sm"):
                sys.exit("bad arm " + nm)
            if b == "u" and c.get("threads_u"):
                args += ["-t", str(c["threads_u"]), "-tb", str(c["threads_u"])]
            args, dropped = filt(args, help_flags(c, b))
            aenv = bin_env(c, b)
            if c.get("mask_env") and t != "m0sm":
                aenv.update(c["mask_env"])
            arms.append({"name": nm, "cmd": args, "port": 18431, "ready_s": 1200, "extra_body": EX, "env": aenv, "files": fw,
                         "dropped": dropped})
        groups.append({"name": g, "arms": arms})
        for a in arms:
            print(g, a["name"], " ".join(a["cmd"]), ("DROPPED: %s" % a["dropped"]) if a.get("dropped") else "", flush=True)
    json.dump({"prompts": os.path.join(HERE, "prompts.json"), "rounds": int(c.get("rounds", 3)), "groups": groups,
               "scens": c.get("scens", ["pp8k", "d0", "d16k", "chat", "copy"]), "mem": c.get("mem", "nvidia"),
               "idle_mib": int(c.get("idle_mib", 1500))}, open(out_path, "w", encoding="utf-8"), indent=1)


# ------------------------------------------------------------------ memory probes (MiB) and GPU busy
def mem_now(mode, pid=None):
    try:
        if mode == "nvidia":
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
            rows = [[int(x) for x in ln.split(",")] for ln in o if ln.strip()]
            return sum(r[0] for r in rows), max(r[1] for r in rows)
        if mode == "amdgpu":
            tot, busy = 0, 0
            for d in sorted(os.listdir("/sys/class/drm")):
                p = "/sys/class/drm/%s/device" % d
                if not re.fullmatch(r"card\d+", d) or not os.path.exists(p + "/mem_info_vram_used"):
                    continue
                for f in ("mem_info_vram_used", "mem_info_gtt_used"):
                    try:
                        tot += int(open(p + "/" + f).read()) >> 20
                    except Exception:
                        pass
                try:
                    busy = max(busy, int(open(p + "/gpu_busy_percent").read()))
                except Exception:
                    pass
            return tot, busy
        if mode == "mac" and pid:
            o = subprocess.run(["ps", "-o", "rss=", "-g", str(pid)], capture_output=True, text=True, timeout=10).stdout.split()
            if not o:
                o = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=10).stdout.split()
            return sum(int(x) for x in o) >> 10, 0
    except Exception:
        pass
    return -1, -1


def other_servers(own=None):
    try:
        if WIN:
            o = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=30).stdout
            return [ln for ln in o.splitlines() if "llama-server" in ln]
        o = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True, timeout=10).stdout.split()
        return [p for p in o if p != str(own)]
    except Exception:
        return []


def avail_mib():
    """b4: host available memory (MiB). Linux: MemAvailable; Windows: GlobalMemoryStatusEx ullAvailPhys. -1 if unknown."""
    try:
        if WIN:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS(); m.dwLength = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys >> 20
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) >> 10
    except Exception:
        pass
    return -1


def gpu_free_mib():
    """b4: Linux amdgpu sysfs (vram_total - vram_used) + (gtt_total - gtt_used), MiB; -1 if unknown."""
    if WIN:
        return -1
    try:
        tot = 0; seen = False
        for d in sorted(os.listdir("/sys/class/drm")):
            p = "/sys/class/drm/%s/device" % d
            if not re.fullmatch(r"card\d+", d) or not os.path.exists(p + "/mem_info_vram_used"):
                continue
            for a, b in (("mem_info_vram_total", "mem_info_vram_used"), ("mem_info_gtt_total", "mem_info_gtt_used")):
                tot += (int(open(p + "/" + a).read()) - int(open(p + "/" + b).read())) >> 20; seen = True
        return tot if seen else -1
    except Exception:
        return -1


class Sampler(threading.Thread):
    def __init__(s, mode, pid):
        super().__init__(daemon=True); s.mode = mode; s.pid = pid; s.stop = False; s.peak = 0; s.avail_min = None; s.gfree_min = None

    def run(s):
        while not s.stop:
            m, _ = mem_now(s.mode, s.pid)
            s.peak = max(s.peak, m)
            av = avail_mib(); gf = gpu_free_mib()
            if av >= 0:
                s.avail_min = av if s.avail_min is None else min(s.avail_min, av)
            if gf >= 0:
                s.gfree_min = gf if s.gfree_min is None else min(s.gfree_min, gf)
            time.sleep(0.5)


def kill_tree(p):
    try:
        if WIN:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=60)
        else:
            os.killpg(p.pid, signal.SIGTERM)
        p.wait(30)
    except Exception:
        try:
            if not WIN:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait(10)
        except Exception:
            pass


def launch(arm, out, rnd, P, scens, rf, mode, idle_mib):
    log = os.path.join(out, "srv_%s_r%d.log" % (arm["name"], rnd))
    env = dict(os.environ); env.update({k: str(v) for k, v in (arm.get("env") or {}).items()})
    port = arm.get("port", 18431)
    lf = open(log, "w", encoding="utf-8", errors="replace")
    tp = time.time()
    for f in arm.get("files", []):  # page-cache pre-read (not timed)
        try:
            with open(f, "rb") as fh:
                while fh.read(1 << 24):
                    pass
        except Exception as e:
            lf.write("[h8bench] pre-read failed %s %s\n" % (f, e))
    lf.write("[h8bench] pre-read %.1f s\n" % (time.time() - tp)); lf.flush()
    tw = time.time()
    while True:
        busy = qbench.health(port, arm.get("health", "/health"))
        mem, util = mem_now(mode)
        others = other_servers()
        idle = not busy and not others and (mode == "mac" or (mem < idle_mib and util < 10))
        if idle or time.time() - tw > 180:
            break
        time.sleep(5)
    lf.write("[h8bench] pre-launch mem %s MiB util %s%% port_busy %s other_servers %s waited %.0f s\n" % (mem, util, busy, others, time.time() - tw)); lf.flush()
    if not idle:
        rf.write(json.dumps({"arm": arm["name"], "round": rnd, "status": "stale_gpu_or_port", "mem": mem, "util": util,
                             "port_busy": bool(busy), "others": len(others)}) + "\n"); rf.flush()
        lf.close(); return
    base_mem = mem if mode != "mac" else 0
    t0 = time.time()
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    p = subprocess.Popen(arm["cmd"], stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=arm.get("cwd"), **kw)
    smp = Sampler(mode, p.pid); smp.start()
    base = {"arm": arm["name"], "round": rnd, "pid": p.pid}
    ok = False
    while time.time() - t0 < arm.get("ready_s", 1200):
        if p.poll() is not None:
            break
        if qbench.health(port, arm.get("health", "/health"), arm.get("health_key")):
            ok = True; break
        time.sleep(1)
    load_s = round(time.time() - t0, 1)
    if not ok:
        rf.write(json.dumps(dict(base, status="no_server", rc=p.poll(), load_s=load_s)) + "\n"); rf.flush()
    else:
        R = P["rounds"][rnd % len(P["rounds"])]
        extra = arm.get("extra_body") or {}
        try:
            qbench.chat(port, [{"role": "user", "content": "Say hello in five words."}], 16, extra)
        except Exception as e:
            print("warmup failed", arm["name"], e, flush=True)
        for s in scens:
            try:
                for row in qbench.scenario(port, s, R, extra):
                    rf.write(json.dumps(dict(base, status="ok", scen=s, load_s=load_s, **row)) + "\n"); rf.flush()
            except Exception as e:
                rf.write(json.dumps(dict(base, status="req_error", scen=s, err=str(e)[:200], alive=p.poll() is None)) + "\n"); rf.flush()
                if p.poll() is not None:
                    break
    smp.stop = True
    time.sleep(1.2)
    rf.write(json.dumps(dict(base, status="peak", vram_mib=max(0, smp.peak - max(0, base_mem)), mem_raw=smp.peak, base_mib=base_mem,
                             mem_mode=mode, load_s=load_s, alive=p.poll() is None, avail_min_mib=smp.avail_min,
                             gpu_free_min_mib=smp.gfree_min)) + "\n"); rf.flush()
    kill_tree(p)
    lf.close()
    time.sleep(3)


def run(plan_path, out, only=None, rounds=None, groups=None):
    pl = json.load(open(plan_path, encoding="utf-8"))
    P = json.load(open(pl["prompts"], encoding="utf-8"))
    n = rounds or pl["rounds"]
    for g in pl["groups"]:
        if groups and g["name"] not in groups:
            continue
        arms = [a for a in g["arms"] if not only or a["name"] in only]
        if not arms:
            continue
        od = os.path.join(out, g["name"]); os.makedirs(od, exist_ok=True)
        rf = open(os.path.join(od, "rows.jsonl"), "a", encoding="utf-8")
        for r in range(n):
            for a in arms[r % len(arms):] + arms[:r % len(arms)]:
                print(time.strftime("%H:%M:%S"), "group", g["name"], "round", r, "arm", a["name"], flush=True)
                launch(a, od, r, P, pl["scens"], rf, pl["mem"], pl["idle_mib"])
        rf.close()
    print("=== H8BENCH DONE ===", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "plan":
        plan(a[1], a[2])
    elif a[0] == "run":
        opt = lambda k: a[a.index(k) + 1].split(",") if k in a else None  # noqa: E731
        run(a[1], a[2], opt("--only"), int(a[a.index("--rounds") + 1]) if "--rounds" in a else None, opt("--groups"))
