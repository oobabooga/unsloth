#!/usr/bin/env python3
"""Ornith-1.5-122B vs Qwen3.5-122B-A10B on gfx1151: MTP on vs off, HIP and Vulkan from one llama.cpp sha.

usage: ornith.py WORKDIR LEG    (LEG = ornith-q4 | ornith-q5 | qwen35-q4)
Per backend (HIP, Vulkan), fully on GPU, -fa on, -lm none (no mmap), -c 262144 if it loads:
  bench   llama-bench pp512/tg128 at -d 0 (r3)
  server  llama-server, 1 warmup + 3 timed 256-token turns per arm: off, draft-mtp n-max 2 (Ornith only)
          accept rate per arm, peak GTT + RAM, TTFT on a ~4000-token prompt (2 reps)
  studio  (ornith-q4, STUDIO=1) Unsloth Studio main, `unsloth run` default load: llama-server argv + one warm turn
Writes OUT/status.json, OUT/SUMMARY.md and one log per run. Public inputs only, no token.
"""
import glob, json, os, platform, re, secrets, shutil, signal, statistics, subprocess, sys, threading, time, urllib.request

LLAMA_REPO = "https://github.com/unslothai/llama.cpp"
LLAMA_SHA = os.environ["LLAMA_SHA"]
STUDIO_REPO = "https://github.com/unslothai/unsloth"
STUDIO_SHA = os.environ.get("STUDIO_SHA", "")
THEROCK_IDX = "https://repo.amd.com/rocm/whl/gfx1151/"
LEGS = {
    "ornith-q4": ("unsloth/Ornith-1.5-122B-GGUF", "UD-Q4_K_XL", True),
    "ornith-q5": ("unsloth/Ornith-1.5-122B-GGUF", "UD-Q5_K_XL", True),
    "qwen35-q4": ("unsloth/Qwen3.5-122B-A10B-GGUF", "UD-Q4_K_XL", False),
}
CTX_LADDER = (262144, 131072, 65536)
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, seed=1234)
TURNS = [
    "Write a Python function that parses an ISO 8601 duration string like P3DT4H5M into total seconds, with tests.",
    "Explain how a write-ahead log keeps a database consistent after a crash, step by step.",
    "Write a bash script that finds the ten largest files under a directory and prints them as a table.",
    "Implement a thread-safe LRU cache in C++ with get and put, and explain the locking.",
]

W = os.path.abspath(sys.argv[1]); LEG = sys.argv[2]
REPO, QUANT, HAS_MTP = LEGS[LEG]
OUT = os.path.join(W, "out"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
st = {"leg": LEG, "repo": REPO, "quant": QUANT, "llama_sha": LLAMA_SHA, "void": [], "notes": [],
      "bench": {}, "server": {}, "studio": {}}


def log(*a):
    print("[%6.1f min]" % ((time.time() - T0) / 60), *a, flush=True)


def save():
    json.dump(st, open(os.path.join(OUT, "status.json"), "w"), indent=1, default=str)


def run(cmd, logf, env=None, timeout=None, cwd=None, stdout_file=None):
    with open(logf, "a", encoding="utf-8", errors="replace") as lf:
        lf.write("$ %s\n" % " ".join(cmd)); lf.flush()
        so = open(stdout_file, "w") if stdout_file else lf
        try:
            return subprocess.run(cmd, stdout=so, stderr=lf, env=env, timeout=timeout, cwd=cwd).returncode
        except subprocess.TimeoutExpired:
            lf.write("TIMEOUT %s s\n" % timeout); return 124
        except OSError as e:
            lf.write("OSError %s\n" % e); return 127
        finally:
            if stdout_file:
                so.close()


# ---------- memory sampler: GTT used (amdgpu sysfs) and RAM used (MemTotal - MemAvailable) ----------
def _gtt_file():
    for d in sorted(os.listdir("/sys/class/drm")) if os.path.isdir("/sys/class/drm") else []:
        p = "/sys/class/drm/%s/device/mem_info_gtt_used" % d
        if re.fullmatch(r"card\d+", d) and os.path.exists(p):
            return p


GTT = _gtt_file()


def mem_now():
    g = int(open(GTT).read()) if GTT else 0
    mi = dict(l.split(":", 1) for l in open("/proc/meminfo"))
    kb = lambda k: int(mi[k].split()[0]) * 1024
    return g, kb("MemTotal") - kb("MemAvailable")


class Peak:
    def __init__(self):
        self.g0, self.r0 = mem_now(); self.g = self.g0; self.r = self.r0; self._stop = threading.Event()
        self.t = threading.Thread(target=self._loop, daemon=True); self.t.start()

    def _loop(self):
        while not self._stop.wait(0.5):
            g, r = mem_now(); self.g = max(self.g, g); self.r = max(self.r, r)

    def stop(self):
        self._stop.set(); self.t.join()
        G = 2 ** 30
        return {"gtt_before_gib": round(self.g0 / G, 2), "gtt_peak_gib": round(self.g / G, 2),
                "ram_used_before_gib": round(self.r0 / G, 2), "ram_used_peak_gib": round(self.r / G, 2)}


# ---------- host ----------
def host():
    h = {"runner": os.environ.get("RUNNER_NAME") or platform.node(), "kernel": platform.release()}
    try:
        h["os"] = re.search(r'PRETTY_NAME="([^"]+)"', open("/etc/os-release").read()).group(1)
    except Exception:  # noqa: BLE001
        pass
    for r in ("rocminfo", "/opt/rocm/bin/rocminfo"):
        try:
            t = subprocess.run([r], capture_output=True, text=True, timeout=60).stdout
            h["gpu"] = sorted({x.strip() for x in re.findall(r"Marketing Name:\s*(.+)", t) if "Radeon" in x})
            h["gfx"] = sorted(set(re.findall(r"gfx\d+[a-z]?", t)))
            break
        except Exception:  # noqa: BLE001
            pass
    for f in ("mem_info_vram_total", "mem_info_gtt_total"):
        try:
            h[f] = int(open(GTT.replace("mem_info_gtt_used", f)).read())
        except Exception:  # noqa: BLE001
            pass
    h["mem_total"] = open("/proc/meminfo").readline().strip()
    return h


# ---------- model download (background) ----------
def download():
    env = dict(os.environ, HF_HUB_ENABLE_HF_TRANSFER="1")
    t = time.time()
    rc = run(["hf", "download", REPO, "--include", "%s/*" % QUANT], os.path.join(OUT, "download.log"), env=env, timeout=4 * 3600)
    st["download_s"] = round(time.time() - t); st["download_rc"] = rc
    snap = None
    root = os.path.join(os.environ["HF_HOME"], "hub", "models--" + REPO.replace("/", "--"), "snapshots")
    for s in (os.listdir(root) if os.path.isdir(root) else []):
        d = os.path.join(root, s, QUANT)
        shards = sorted(f for f in os.listdir(d) if f.endswith(".gguf")) if os.path.isdir(d) else []
        if shards:
            snap = os.path.join(d, shards[0]); st["model_files"] = shards; st["model_rev"] = s
    st["model_path"] = snap
    log("download rc", rc, "in", st["download_s"], "s ->", snap)


# ---------- toolchains and builds ----------
def hip_env():
    env = dict(os.environ)
    if os.path.exists("/opt/rocm/lib/llvm/bin/clang++") and os.path.exists("/opt/rocm/lib/cmake/hip"):
        R, llvm = "/opt/rocm", "/opt/rocm/lib/llvm/bin"; st["rocm"] = {"kind": "opt", "root": R}
    else:
        vd = os.path.join(W, "venv_rocm"); py = os.path.join(vd, "bin", "python")
        if not os.path.exists(py):
            subprocess.run([sys.executable, "-m", "venv", vd], timeout=600)
        r = subprocess.run([py, "-m", "pip", "install", "-q", "--index-url", THEROCK_IDX, "rocm[libraries,devel]"],
                           capture_output=True, text=True, timeout=3000)
        open(os.path.join(OUT, "pip_rocm.log"), "w").write(r.stdout[-8000:] + r.stderr[-8000:])
        rs = os.path.join(vd, "bin", "rocm-sdk")
        subprocess.run([rs, "init"], capture_output=True, timeout=1200)
        R = subprocess.run([rs, "path", "--root"], capture_output=True, text=True).stdout.strip()
        if not R or not os.path.exists(os.path.join(R, "lib", "llvm", "bin", "clang++")):
            return None
        llvm = os.path.join(R, "lib", "llvm", "bin"); st["rocm"] = {"kind": "therock-pip", "root": R}
    try:
        st["rocm"]["hip_version"] = subprocess.run([os.path.join(R, "bin", "hipconfig"), "--version"],
                                                   capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    env.update(HIP_PATH=R, ROCM_PATH=R, HIP_PLATFORM="amd", PATH=os.path.join(R, "bin") + ":" + llvm + ":" + env.get("PATH", ""))
    for root, _, files in os.walk(R):
        if "ocml.bc" in files:
            env["HIP_DEVICE_LIB_PATH"] = root; break
    return env, ["-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF", "-DCMAKE_PREFIX_PATH=" + R,
                 "-DCMAKE_C_COMPILER=" + os.path.join(llvm, "clang"), "-DCMAKE_CXX_COMPILER=" + os.path.join(llvm, "clang++"),
                 "-DCMAKE_HIP_COMPILER=" + os.path.join(llvm, "clang++")]


def fetch_src():
    S = os.path.join(W, "src"); shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    gl = os.path.join(OUT, "git.log")
    for c in (["git", "init", "-q"], ["git", "fetch", "-q", "--depth", "1", LLAMA_REPO, LLAMA_SHA], ["git", "checkout", "-q", "FETCH_HEAD"]):
        if run(c, gl, cwd=S):
            st["void"].append("source fetch failed"); return None
    st["built_sha"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=S, capture_output=True, text=True).stdout.strip()
    return S


def build(S, name):
    if name == "hip":
        r = hip_env()
        if r is None:
            st["notes"].append("no HIP toolchain, HIP arm skipped"); return None
        env, extra = r
    else:
        env, extra = dict(os.environ), ["-DGGML_VULKAN=ON"]
        lib = next((x for x in sorted(glob.glob("/usr/lib/x86_64-linux-gnu/libvulkan.so*") + glob.glob("/usr/lib64/libvulkan.so*"))), None)
        if lib:
            extra.append("-DVulkan_LIBRARY=" + lib)
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
             "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
             "-DLLAMA_FATAL_WARNINGS=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF"]
    Bd = os.path.join(W, "build-" + name); t = time.time()
    if run(["cmake", "-S", S, "-B", Bd] + flags + extra, os.path.join(OUT, "cmake-%s.log" % name), env=env):
        st["notes"].append("%s cmake failed" % name); return None
    if run(["cmake", "--build", Bd, "--target", "llama-bench", "llama-server", "-j", str(os.cpu_count() or 16)],
           os.path.join(OUT, "build-%s.log" % name), env=env):
        st["notes"].append("%s build failed" % name); return None
    d = os.path.join(W, "bins-" + name); shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    for root, _, files in os.walk(Bd):
        for f in files:
            if ".so" in f and not os.path.exists(os.path.join(d, f)):
                shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st.setdefault("build_s", {})[name] = round(time.time() - t); log(name, "built in", st["build_s"][name], "s")
    return d


def benv(d):
    e = dict(os.environ)
    libs = [d] + ([os.path.join(st["rocm"]["root"], "lib")] if st.get("rocm") else [])
    libs += [p for p in ("/opt/rocm/lib", "/opt/rocm/lib/llvm/lib") if os.path.isdir(p)]
    e["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [e.get("LD_LIBRARY_PATH", "")])
    for k in [k for k in e if k.startswith("GGML_") or k.startswith("LLAMA_ARG_")]:
        e.pop(k)
    return e


def device(d, name):
    """Pin the GPU so a silent CPU fallback fails instead of producing plausible numbers."""
    lf = os.path.join(OUT, "devices-%s.log" % name)
    run([os.path.join(d, "llama-server"), "--list-devices"], lf, env=benv(d), timeout=300)
    txt = open(lf, errors="replace").read()
    want = "ROCm0" if name == "hip" else "Vulkan0"
    if not re.search(r"^\s*%s\b" % want, txt, re.M):
        st["notes"].append("%s: %s not listed, arm skipped" % (name, want)); return None
    st.setdefault("devices", {})[name] = [l.strip() for l in txt.splitlines() if re.match(r"\s*(ROCm|Vulkan)\d", l)]
    return want


# ---------- llama-bench ----------
def bench(d, name, dev, M):
    out = st["bench"].setdefault(name, [])
    for depth, reps in ((0, 3),):
        tag = "bench-%s-d%d" % (name, depth); pk = Peak(); t = time.time()
        rc = run([os.path.join(d, "llama-bench"), "-m", M, "-dev", dev, "-ngl", "99", "-fa", "1", "-lm", "none",
                  "-p", "512", "-n", "128", "-d", str(depth), "-r", str(reps), "-o", "jsonl"],
                 os.path.join(OUT, tag + ".err"), env=benv(d), timeout=5400, stdout_file=os.path.join(OUT, tag + ".jsonl"))
        row = {"depth": depth, "reps": reps, "rc": rc, "wall_s": round(time.time() - t), **pk.stop()}
        for l in open(os.path.join(OUT, tag + ".jsonl"), errors="replace"):
            if l.startswith("{"):
                j = json.loads(l)
                row["pp512" if j.get("n_prompt", 0) > 0 else "tg128"] = round(j["avg_ts"], 2)
                row["stddev_" + ("pp512" if j.get("n_prompt", 0) > 0 else "tg128")] = round(j.get("stddev_ts", 0), 2)
        out.append(row); save(); log(tag, row)
        time.sleep(5)


# ---------- llama-server ----------
KEYS = {}


def http(port, path, body=None, timeout=1800):
    h = {"Content-Type": "application/json"}
    if port in KEYS:
        h["Authorization"] = "Bearer " + KEYS[port]
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path),
                                 data=json.dumps(body).encode() if body is not None else None, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_health(port, proc, limit):
    t = time.time()
    while time.time() - t < limit:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            if http(port, "/health", timeout=5).get("status") == "ok":
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    return False


def kill(proc):
    if proc and proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()


def chat(port, text, n=256):
    body = dict(messages=[{"role": "user", "content": text}], max_tokens=n, ignore_eos=True, cache_prompt=False,
                stream=False, **SAMPLING)
    t = time.time(); j = http(port, "/v1/chat/completions", body); wall = time.time() - t
    tm = j.get("timings", {})
    return {"wall_s": round(wall, 2), "predicted_n": tm.get("predicted_n"), "tg": round(tm.get("predicted_per_second", 0), 2),
            "prompt_n": tm.get("prompt_n"), "pp": round(tm.get("prompt_per_second", 0), 2),
            "draft_n": tm.get("draft_n", 0), "draft_n_accepted": tm.get("draft_n_accepted", 0)}


def long_prompt(port):
    base = ("The following is a section of an engineering design review. Each paragraph describes a subsystem, its "
            "failure modes, the monitoring that catches them, and the open questions the team still has. ")
    para = ("Subsystem %d handles request routing between the edge tier and the storage tier. When a node drops out the "
            "router retries on a replica after a jittered backoff, and the health checker marks the node degraded after "
            "three consecutive misses. Open question %d: should the retry budget scale with the replica count or stay fixed? ")
    text = base; i = 0
    while True:
        i += 1; text += para % (i, i)
        if i % 10 == 0:
            n = len(http(port, "/tokenize", {"content": text})["tokens"])
            if n >= 3900:
                break
    return text + "\nList every open question above and propose an answer to each.", n


def ttft(port, text):
    t = time.time()
    j = http(port, "/v1/chat/completions", dict(messages=[{"role": "user", "content": text}], max_tokens=1, cache_prompt=False,
                                                 stream=False, **SAMPLING))
    tm = j.get("timings", {})
    return {"wall_s": round(time.time() - t, 2), "prompt_n": tm.get("prompt_n"), "prompt_ms": round(tm.get("prompt_ms", 0)),
            "pp": round(tm.get("prompt_per_second", 0), 2)}


def server_arm(d, name, dev, M, arm, nmax, port):
    key = "%s/%s" % (name, arm)
    for ctx in CTX_LADDER:
        tag = "server-%s-%s-c%d" % (name, arm, ctx)
        cmd = [os.path.join(d, "llama-server"), "-m", M, "-dev", dev, "-ngl", "99", "-fa", "on", "-lm", "none", "-c", str(ctx),
               "--parallel", "1", "--port", str(port), "--host", "127.0.0.1", "--no-webui", "--metrics"]
        if nmax:
            cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(nmax)]
        lf = open(os.path.join(OUT, tag + ".log"), "w")
        lf.write("$ %s\n" % " ".join(cmd)); lf.flush()
        pk = Peak(); t = time.time()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=benv(d))
        ok = wait_health(port, proc, 2400)
        res = {"ctx": ctx, "load_s": round(time.time() - t), "argv": cmd[1:]}
        if not ok:
            kill(proc); lf.close(); res.update(pk.stop(), loaded=False)
            st["server"].setdefault(key + "/failed_loads", []).append(res); save()
            log(key, "did not load at c", ctx); time.sleep(10); continue
        res["loaded"] = True
        try:
            res["turns"] = []
            for i, p in enumerate(TURNS):
                r = chat(port, p); r["warmup"] = i < 1; res["turns"].append(r); log(key, "turn", i, r)
            text, n = long_prompt(port); res["ttft_prompt_tokens"] = n
            res["ttft"] = [ttft(port, text)]
            log(key, "ttft", res["ttft"])
        except Exception as e:  # noqa: BLE001
            res["error"] = "%s: %s" % (type(e).__name__, e); log(key, "error", res["error"])
        res.update(pk.stop())
        kill(proc); lf.close()
        timed = [x for x in res.get("turns", []) if not x["warmup"]]
        if timed:
            res["tg_mean"] = round(statistics.mean(x["tg"] for x in timed), 2)
            res["tg_min"] = min(x["tg"] for x in timed); res["tg_max"] = max(x["tg"] for x in timed)
            dn = sum(x["draft_n"] or 0 for x in timed); da = sum(x["draft_n_accepted"] or 0 for x in timed)
            res["accept_rate"] = round(da / dn, 3) if dn else None
        txt = open(os.path.join(OUT, tag + ".log"), errors="replace").read()
        res["log_mtp"] = [l for l in txt.splitlines() if re.search(r"mtp|draft acceptance|speculative", l, re.I)][:12]
        st["server"][key] = res; save(); time.sleep(10)
        return


# ---------- Unsloth Studio default load ----------
def studio():
    S = os.path.join(W, "studio-src"); H = os.path.join(W, "studio-home"); lf = os.path.join(OUT, "studio-install.log")
    for c in (["git", "init", "-q", S], ["git", "-C", S, "fetch", "-q", "--depth", "1", STUDIO_REPO, STUDIO_SHA],
              ["git", "-C", S, "checkout", "-q", "FETCH_HEAD"]):
        if run(c, lf):
            st["studio"]["error"] = "clone failed"; return
    env = dict(os.environ, UNSLOTH_STUDIO_HOME=H, UNSLOTH_SKIP_AUTOSTART="1")
    for k in [k for k in env if k.startswith("GGML_") or k.startswith("LLAMA_ARG_")]:
        env.pop(k)
    t = time.time()
    rc = run(["bash", "install.sh", "--local"], lf, env=env, cwd=S, timeout=3600)
    st["studio"].update(sha=subprocess.run(["git", "-C", S, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                        install_rc=rc, install_s=round(time.time() - t))
    exe = os.path.join(H, "unsloth_studio", "bin", "unsloth")
    if rc or not os.path.exists(exe):
        st["studio"]["error"] = "install failed"; return
    pw = secrets.token_hex(12); print("::add-mask::" + pw, flush=True)
    port = 8899
    cmd = [exe, "run", "--model", REPO, "--gguf-variant", QUANT, "--yes", "--api-only", "--port", str(port), "--password", pw]
    rl = open(os.path.join(OUT, "studio-run.log"), "w")
    pk = Peak(); t = time.time()
    proc = subprocess.Popen(cmd, stdout=rl, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    srv = None
    while time.time() - t < 3600 and proc.poll() is None and srv is None:
        time.sleep(5)
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                a = open("/proc/%s/cmdline" % pid, "rb").read().split(b"\0")
            except OSError:
                continue
            if a and os.path.basename(a[0].decode(errors="replace")) == "llama-server" and QUANT.encode() in b" ".join(a):
                srv = (int(pid), [x.decode(errors="replace") for x in a if x])
    if srv is None:
        st["studio"]["error"] = "no llama-server seen (run rc %s)" % proc.poll(); _kill_group(proc); rl.close(); return
    pid, argv = srv
    st["studio"]["argv"] = argv
    try:
        envp = open("/proc/%d/environ" % pid, "rb").read().split(b"\0")
        st["studio"]["server_env"] = sorted(x.decode(errors="replace") for x in envp
                                            if re.match(rb"(GGML_|LLAMA_|HIP_|ROCR_|HSA_|GPU_)", x))
    except OSError:
        pass
    sport = int(argv[argv.index("--port") + 1]) if "--port" in argv else None
    st["studio"]["server_port"] = sport
    if sport and "--api-key-file" in argv:
        try:
            KEYS[sport] = open(argv[argv.index("--api-key-file") + 1]).read().strip()
            print("::add-mask::" + KEYS[sport], flush=True)
        except OSError:
            pass
    if sport and wait_health(sport, None, 2400):
        st["studio"]["load_s"] = round(time.time() - t)
        try:
            st["studio"]["warmup"] = chat(sport, TURNS[0])
            st["studio"]["turn"] = chat(sport, TURNS[2])
        except Exception as e:  # noqa: BLE001
            st["studio"]["error"] = "%s: %s" % (type(e).__name__, e)
    else:
        st["studio"]["error"] = "llama-server never healthy"
    st["studio"].update(pk.stop())
    _kill_group(proc); rl.close()
    lp = os.path.join(OUT, "studio-run.log")
    open(lp, "w").write(re.sub(r"sk-unsloth-[0-9a-f]+", "sk-unsloth-REDACTED", open(lp, errors="replace").read()))
    save(); log("studio", st["studio"])


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGINT); proc.wait(90)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass
    subprocess.run(["pkill", "-u", str(os.getuid()), "-x", "llama-server"])


# ---------- summary ----------
def summary():
    L = ["# %s %s on gfx1151, llama.cpp %s" % (REPO, QUANT, (st.get("built_sha") or LLAMA_SHA)[:10]), "",
         "host: `%s`" % json.dumps(st.get("host")), "rocm: `%s`" % json.dumps(st.get("rocm")),
         "devices: `%s`" % json.dumps(st.get("devices")), "model rev: %s, download %s s" % (st.get("model_rev"), st.get("download_s")), ""]
    L += ["## llama-bench (t/s, -fa 1, -lm none, -ngl 99)", "", "| backend | depth | pp512 | tg128 | peak GTT GiB | peak RAM used GiB | rc |",
          "|---|---|---|---|---|---|---|"]
    for b, rows in st["bench"].items():
        for r in rows:
            L.append("| %s | %d | %s | %s | %s | %s | %s |" % (b, r["depth"], r.get("pp512"), r.get("tg128"), r["gtt_peak_gib"],
                                                             r["ram_used_peak_gib"], r["rc"]))
    L += ["", "## llama-server, 3 timed 256-token turns after 1 warmup", "",
          "| backend/arm | ctx | tg mean [min-max] | accept | TTFT ~4k tok (s) | pp on it (t/s) | peak GTT GiB | peak RAM used GiB |",
          "|---|---|---|---|---|---|---|---|"]
    for k, r in st["server"].items():
        if k.endswith("/failed_loads"):
            L.append("| %s | %s | did not load | | | | | |" % (k, [x["ctx"] for x in r])); continue
        tt = r.get("ttft") or [{}]
        L.append("| %s | %s | %s [%s-%s] | %s | %s | %s | %s | %s |" % (
            k, r["ctx"], r.get("tg_mean"), r.get("tg_min"), r.get("tg_max"), r.get("accept_rate"), tt[-1].get("wall_s"),
            tt[-1].get("pp"), r["gtt_peak_gib"], r["ram_used_peak_gib"]))
    if st["studio"]:
        L += ["", "## Unsloth Studio default load", "", "```", json.dumps(st["studio"], indent=1), "```"]
    if st["notes"] or st["void"]:
        L += ["", "notes: %s" % st["notes"], "void: %s" % st["void"]]
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    st["host"] = host(); save(); log("host", st["host"])
    if "gfx1151" not in json.dumps(st["host"].get("gfx")):
        st["void"].append("no gfx1151"); save(); summary(); return 1
    dl = threading.Thread(target=download); dl.start()
    S = fetch_src()
    if not S:
        save(); summary(); return 1
    bins = {n: build(S, n) for n in ("hip", "vulkan")}
    save(); dl.join()
    M = st.get("model_path")
    if not M:
        st["void"].append("model download failed"); save(); summary(); return 1
    port = 8181
    for name in ("hip", "vulkan"):
        d = bins.get(name)
        dev = device(d, name) if d else None
        if not dev:
            continue
        bench(d, name, dev, M)
        arms = [("off", 0)] + ([("mtp2", 2)] if HAS_MTP else [])
        for arm, nmax in arms:
            server_arm(d, name, dev, M, arm, nmax, port); port += 1
    if os.environ.get("STUDIO") == "1" and STUDIO_SHA:
        try:
            studio()
        except Exception as e:  # noqa: BLE001
            st["studio"]["error"] = "%s: %s" % (type(e).__name__, e)
    save(); summary()
    return 0 if (st["bench"] or st["server"]) else 1


if __name__ == "__main__":
    sys.exit(main())
