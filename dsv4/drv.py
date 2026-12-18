#!/usr/bin/env python3
"""dsv4 crash matrix driver (AMD CI gfx1151, Linux or Windows): DeepSeek-V4.1-Flash-1214 GGUF through Unsloth Studio's real launch.

preflight (disk, RAM, swap, GTT, host model caches) -> anonymous HF download (pinned snapshot, sizes checked) in parallel with the
official Studio installer (unsloth.ai/install.sh | install.ps1, own UNSLOTH_STUDIO_HOME) -> Studio up -> /api/inference/load with UI
defaults -> 3-turn chat, ~16K-token prompt, ~5 min decode, all through Studio's /v1/chat/completions. A monitor thread samples
memory (system, swap, GTT/VRAM, llama-server RSS) and records every llama-server spawn (argv) and exit. Writes only under --work.
No token or secret is used or sent.
"""
import argparse, glob, json, os, re, secrets, shutil, socket, subprocess, sys, threading, time, urllib.request, urllib.error
from pathlib import Path

WIN = os.name == "nt"
REPO = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
SHA = "d84dcdef7b153330554f89c54070152486b12b8f"
HERE = Path(__file__).resolve().parent
T0 = time.time()
FILES = json.loads((HERE / "files.json").read_text(encoding="utf-8"))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)

WATCHDOG_MIB = int(os.environ.get("DSV4_WATCHDOG_MIB", "2048"))
A = None; O = None; RES = {"events": [], "notes": []}; LOGF = None
LOCK = threading.Lock()


def log(*a):
    s = "[%s +%ds] %s" % (time.strftime("%H:%M:%S"), int(time.time() - T0), " ".join(str(x) for x in a))
    print(s, flush=True)
    if LOGF:
        LOGF.write(s + "\n"); LOGF.flush()


def save():
    with LOCK:
        (O / "result.json").write_text(json.dumps(RES, indent=1, default=str), encoding="utf-8")


def ev(kind, **kw):
    e = {"t": round(time.time() - T0, 1), "kind": kind, **kw}
    with LOCK:
        RES["events"].append(e)
    log("EVENT", kind, json.dumps(kw, default=str)[:600])
    save()


def run(cmd, timeout=600, **kw):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, **kw)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:  # noqa: BLE001
        return -1, "%s: %s" % (type(e).__name__, e)


# ------------------------------------------------------------------ host facts
def gtt():
    out = {}
    for d in glob.glob("/sys/class/drm/card*/device"):
        for k in ("mem_info_gtt_total", "mem_info_gtt_used", "mem_info_vram_total", "mem_info_vram_used", "mem_info_vis_vram_used"):
            try:
                out.setdefault(os.path.basename(os.path.dirname(d)), {})[k] = int(open(os.path.join(d, k)).read().strip())
            except Exception:  # noqa: BLE001
                pass
    return out


def meminfo():
    import psutil
    vm = psutil.virtual_memory(); sw = psutil.swap_memory()
    return {"total": vm.total, "avail": vm.available, "used": vm.total - vm.available, "swap_total": sw.total, "swap_used": sw.used}


def preflight():
    import psutil
    P = {"runner": os.environ.get("RUNNER_NAME"), "os": sys.platform, "cpus": os.cpu_count(), "mem": meminfo(), "gtt": gtt(), "disks": {}}
    cands = set()
    for p in psutil.disk_partitions(all=False):
        cands.add(p.mountpoint)
    for v in ("RUNNER_TEMP", "AMD_CI_WORK", "AMD_CI_CACHE_ROOT", "HOME", "USERPROFILE", "LOCALAPPDATA", "RUNNER_TOOL_CACHE"):
        if os.environ.get(v):
            cands.add(os.environ[v])
    for c in ("/mnt/scratch", "/var/tmp", "/tmp", "/data", "/mnt"):
        cands.add(c)
    for c in sorted(cands):
        try:
            du = shutil.disk_usage(c)
            w = os.access(c, os.W_OK)
            P["disks"][c] = {"total_gb": round(du.total / 1e9, 1), "free_gb": round(du.free / 1e9, 1), "writable": w}
        except Exception:  # noqa: BLE001
            pass
    if not WIN:
        P["df"] = run(["df", "-h"])[1][-4000:]
        P["swapon"] = run(["bash", "-c", "cat /proc/swaps; cat /proc/meminfo | head -20; cat /sys/module/amdgpu/parameters/gttsize 2>/dev/null; "
                                         "cat /sys/module/ttm/parameters/pages_limit 2>/dev/null; uname -a"])[1][-3000:]
        P["rocminfo"] = run(["bash", "-c", "(command -v rocminfo || echo /opt/rocm/bin/rocminfo) | xargs -I{} sh -c '{} 2>&1' | grep -m6 -E 'Marketing Name|gfx1151|Size:'"])[1][-1500:]
    else:
        P["gpu_wmi"] = run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select Name,DriverVersion,AdapterRAM | Format-List | Out-String; "
                                                                  "Get-CimInstance Win32_PageFileUsage | Format-List | Out-String"])[1][-2500:]
    # host model caches: any DeepSeek-V4 GGUF already on this machine?
    hits = []
    roots = [os.environ.get("AMD_CI_CACHE_ROOT"), "/mnt/scratch", os.path.expanduser("~/.cache/huggingface"), os.environ.get("LOCALAPPDATA")]
    for r in [x for x in roots if x and os.path.isdir(x)]:
        for dp, dn, fn in os.walk(r):
            if dp.count(os.sep) - r.count(os.sep) > 7:
                dn[:] = []
                continue
            for f in fn:
                if f.endswith(".gguf") and ("DeepSeek-V4" in f or "dspark" in f):
                    try:
                        hits.append([os.path.join(dp, f), os.path.getsize(os.path.join(dp, f))])
                    except OSError:
                        pass
    P["host_dsv4_gguf"] = hits[:50]
    return P


# ------------------------------------------------------------------ monitor
class Mon(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = False; self.seen = {}; self.peak = {}; self.phase = "init"; self.series = []
        self.phase_peak = {}
        self.seen_wd = False

    def bump(self, k, v, mode=max):
        if v is None:
            return
        for d in (self.peak, self.phase_peak.setdefault(self.phase, {})):
            d[k] = v if k not in d else mode(d[k], v)

    def run(self):
        import psutil
        last_series = 0
        while not self.stop:
            try:
                m = meminfo()
                if not WIN and m["avail"] < WATCHDOG_MIB * 2**20 and not self.seen_wd:
                    self.seen_wd = True
                    snap = run(["bash", "-c", "cat /proc/meminfo | head -25; cat /proc/swaps; for c in /sys/class/drm/card*/device; do echo $c gtt_used $(cat $c/mem_info_gtt_used) gtt_total $(cat $c/mem_info_gtt_total) vram $(cat $c/mem_info_vram_used); done; "
                                              "ps -eo pid,rss,vsz,comm --sort=-rss | head -8; dmesg -T 2>&1 | tail -20"], timeout=30)[1]
                    lls = sorted(glob.glob(os.path.join(A.work, "studio_home", "logs", "llama-server", "*.log")), key=os.path.getmtime)
                    if lls:
                        snap += "\n--- last 60 lines of %s ---\n" % lls[-1] + "\n".join(Path(lls[-1]).read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
                    (O / "watchdog_snapshot.txt").write_text(snap, encoding="utf-8")
                    ev("watchdog_kill", phase=self.phase, avail_mib=m["avail"] >> 20, swap_used_mib=m["swap_used"] >> 20)
                    for p in psutil.process_iter(["pid", "name"]):
                        if (p.info.get("name") or "").startswith("llama-server"):
                            try:
                                p.kill()
                            except Exception:  # noqa: BLE001
                                pass
                self.bump("sys_used", m["used"]); self.bump("avail_min", m["avail"], min); self.bump("swap_used", m["swap_used"])
                g = gtt()
                gt = sum(v.get("mem_info_gtt_used", 0) for v in g.values()); vr = sum(v.get("mem_info_vram_used", 0) for v in g.values())
                if g:
                    self.bump("gtt_used", gt); self.bump("vram_used", vr)
                rss = 0; alive = []
                for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
                    n = (p.info.get("name") or "").lower()
                    if n.startswith("llama-server"):
                        key = (p.info["pid"], p.info.get("create_time"))
                        alive.append(key)
                        try:
                            mi = p.memory_info(); rss += mi.rss
                            self.bump("llama_rss", mi.rss)
                            if WIN:
                                self.bump("llama_private", getattr(mi, "private", 0))
                        except Exception:  # noqa: BLE001
                            pass
                        if key not in self.seen:
                            self.seen[key] = {"argv": p.info.get("cmdline"), "phase": self.phase, "t": round(time.time() - T0, 1)}
                            ev("llama_spawn", pid=key[0], phase=self.phase, argv=p.info.get("cmdline"))
                for key in list(self.seen):
                    if key not in alive and not self.seen[key].get("gone"):
                        self.seen[key]["gone"] = round(time.time() - T0, 1)
                        ev("llama_exit", pid=key[0], phase=self.phase)
                now = time.time()
                if now - last_series > 15:
                    last_series = now
                    self.series.append([round(now - T0), self.phase, m["used"] >> 20, m["avail"] >> 20, m["swap_used"] >> 20, gt >> 20, vr >> 20, rss >> 20])
            except Exception as e:  # noqa: BLE001
                log("monitor error", e)
            time.sleep(2)


MON = None


# ------------------------------------------------------------------ download
def _get_range(url, fpath, off, ln, stat):
    for att in range(12):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dsv4-crash-matrix/1.0", "Range": "bytes=%d-%d" % (off, off + ln - 1)})
            with urllib.request.urlopen(req, timeout=120) as r, open(fpath, "r+b") as fh:
                if r.status != 206:
                    raise RuntimeError("no range support: HTTP %s" % r.status)
                fh.seek(off); got = 0
                for blk in iter(lambda: r.read(8 << 20), b""):
                    fh.write(blk); got += len(blk)
                if got != ln:
                    raise RuntimeError("short read %d/%d" % (got, ln))
            with LOCK:
                stat["bytes"] += ln
            return
        except Exception as e:  # noqa: BLE001
            stat["retries"] += 1
            time.sleep(min(60, 5 * (att + 1)))
            last = e
    raise RuntimeError("chunk %s@%d failed: %s" % (os.path.basename(fpath), off, last))


def dl_worker(models_root, pats):
    """Plain ranged HTTPS from huggingface.co/<repo>/resolve/<sha>/ (anonymous), 1 GiB chunks x 16 threads, written straight into an HF
    cache layout (snapshots/<sha>/<path> real files + refs/main) so Studio resolves the repo from its cache."""
    import concurrent.futures as cf
    snap = Path(models_root) / "hub" / ("models--" + REPO.replace("/", "--")) / "snapshots" / SHA
    (snap.parent.parent / "refs").mkdir(parents=True, exist_ok=True)
    (snap.parent.parent / "refs" / "main").write_text(SHA, encoding="utf-8")
    stat = {"bytes": 0, "retries": 0}
    jobs = []
    for f, size, _ in [x for x in FILES["common"] + FILES[A.quant] if x[0] in pats]:
        fp = snap / f; fp.parent.mkdir(parents=True, exist_ok=True)
        if fp.exists() and fp.stat().st_size == size and (fp.parent / (fp.name + ".ok")).exists():
            continue
        with open(fp, "wb") as fh:
            fh.truncate(size)
        url = "https://huggingface.co/%s/resolve/%s/%s" % (REPO, SHA, f)
        C = 1 << 30
        for off in range(0, size, C):
            jobs.append((url, str(fp), off, min(C, size - off)))
    t0 = time.time(); rc = 0
    with open(O / "download.log", "a", encoding="utf-8") as lg:
        lg.write("chunks %d\n" % len(jobs))
        with cf.ThreadPoolExecutor(16) as ex:
            futs = [ex.submit(_get_range, *j, stat) for j in jobs]
            for fu in cf.as_completed(futs):
                try:
                    fu.result()
                except Exception as e:  # noqa: BLE001
                    rc = 1; lg.write("FAIL %s\n" % e); lg.flush()
                    for g in futs:
                        g.cancel()
                    break
        lg.write("done rc=%d bytes=%d retries=%d s=%.0f\n" % (rc, stat["bytes"], stat["retries"], time.time() - t0))
    if rc == 0:
        for f, size, _ in FILES["common"] + FILES[A.quant]:
            (snap / f).parent.joinpath(Path(f).name + ".ok").write_text("ok", encoding="utf-8")
    return rc, (str(snap) if rc == 0 else None), time.time() - t0


def du_tree(p):
    n = 0
    for dp, _, fn in os.walk(p):
        for f in fn:
            try:
                n += os.stat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return n


# ------------------------------------------------------------------ Studio
def http(url, payload=None, token=None, timeout=600, method=None):
    h = {"Content-Type": "application/json"}
    if token:
        h["Authorization"] = "Bearer " + token
    d = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=d, headers=h, method=method or ("POST" if d is not None else "GET"))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def install_studio(home):
    env = dict(os.environ, UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_SKIP_AUTOSTART="1", UNSLOTH_NONINTERACTIVE="1", CI="1")
    env.pop("VIRTUAL_ENV", None)
    t0 = time.time(); lp = O / "studio_install.log"
    if A.studio_ref:
        src = Path(A.work) / "unsloth_src"
        for c in (["git", "init", "-q", str(src)], ["git", "-C", str(src), "remote", "add", "origin", "https://github.com/unslothai/unsloth"],
                  ["git", "-C", str(src), "fetch", "-q", "--depth", "1", "origin", A.studio_ref], ["git", "-C", str(src), "checkout", "-q", "FETCH_HEAD"]):
            rc_, out_ = run(c, timeout=900); log("$", " ".join(c), rc_, out_[-300:])
        RES["studio_src"] = run(["git", "-C", str(src), "log", "-1", "--format=%H %ci %s"])[1].strip()
        if WIN:
            cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(src / "install.ps1"), "--local", "--skip-autostart"]
        else:
            cmd = ["bash", str(src / "install.sh"), "--local"]
        cwd_ = str(src)
    elif WIN:
        sp = Path(A.work) / "install.ps1"
        urllib.request.urlretrieve("https://unsloth.ai/install.ps1", sp)
        cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(sp), "--skip-autostart"]
        cwd_ = A.work
    else:
        sp = Path(A.work) / "install.sh"
        urllib.request.urlretrieve("https://unsloth.ai/install.sh", sp)
        cmd = ["sh", str(sp)]
        cwd_ = A.work
    with open(lp, "w", encoding="utf-8") as fh:
        try:
            rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=3600, cwd=cwd_).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    txt = lp.read_text(encoding="utf-8", errors="replace")
    keep = [l[-300:] for l in txt.splitlines() if re.search(r"(?i)(llama|prebuilt|app-b\d|rocm|hip|gfx|torch|vulkan|unsloth==|version|error|fail)", l)]
    RES["install"] = {"rc": rc, "s": round(time.time() - t0), "lines": keep[-80:]}
    log("studio install rc", rc, "in %.0fs" % (time.time() - t0))
    save()
    return rc


def unsloth_exe(home):
    pats = ["**/Scripts/unsloth.exe", "**/bin/unsloth.exe"] if WIN else ["bin/unsloth", "**/bin/unsloth"]
    for p in pats:
        h = sorted(glob.glob(str(home / p), recursive=True), key=len)
        if h:
            return h[0]
    w = shutil.which("unsloth")
    return w


CREDS = {}


class Studio:
    def __init__(self, home, env):
        self.home = home; self.env = env; self.token = None; self.proc = None
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.base = "http://127.0.0.1:%d" % self.port
        self.logp = O / "studio_server.log"

    def up(self):
        exe = unsloth_exe(self.home)
        log("unsloth exe", exe)
        RES["unsloth_exe"] = exe
        fh = open(self.logp, "a", encoding="utf-8")
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
        self.proc = subprocess.Popen([exe, "studio", "-p", str(self.port), "-H", "127.0.0.1"], env=self.env, stdout=fh, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, cwd=A.work, **kw)
        dl = time.time() + 1200
        while time.time() < dl:
            try:
                http(self.base + "/api/health", timeout=5); break
            except Exception:  # noqa: BLE001
                if self.proc.poll() is not None:
                    raise RuntimeError("studio exited rc=%s" % self.proc.returncode)
                time.sleep(3)
        if CREDS.get("pw"):  # a later arm: the bootstrap password was consumed by the first arm's change-password
            tok = http(self.base + "/api/auth/login", {"username": "unsloth", "password": CREDS["pw"]})
        else:
            boot = None
            for _ in range(120):
                c = glob.glob(str(self.home / "**" / ".bootstrap_password"), recursive=True)
                if c and Path(c[0]).read_text(encoding="utf-8").strip():
                    boot = Path(c[0]); break
                time.sleep(1)
            bp = boot.read_text(encoding="utf-8").strip()
            tok = http(self.base + "/api/auth/login", {"username": "unsloth", "password": bp})
            newpw = secrets.token_urlsafe(14)
            try:
                tok = http(self.base + "/api/auth/change-password", {"current_password": bp, "new_password": newpw}, token=tok["access_token"])
                CREDS["pw"] = newpw
            except Exception as e:  # noqa: BLE001
                log("change-password", e); CREDS["pw"] = bp
        self.token = tok["access_token"]
        log("studio up", self.base)

    def get(self, p, timeout=120):
        return http(self.base + p, token=self.token, timeout=timeout)

    def post(self, p, payload, timeout=1800):
        return http(self.base + p, payload, token=self.token, timeout=timeout)


def chat(st, model, msgs, max_tokens, wall, label, extra=None):
    """Streamed chat through Studio's /v1/chat/completions; stops reading after `wall` s of streaming."""
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "stream": True, **(extra or {})}
    req = urllib.request.Request(st.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + st.token})
    t0 = time.time(); first = None; n = 0; text = []; reason = []; fin = None; usage = None; err = None
    try:
        with urllib.request.urlopen(req, timeout=A.req_timeout) as r:
            for raw in r:
                ln = raw.decode("utf-8", errors="replace").strip()
                if ln.startswith("data:") and ln != "data: [DONE]":
                    try:
                        j = json.loads(ln[5:])
                    except Exception:  # noqa: BLE001
                        continue
                    if j.get("error"):
                        err = str(j["error"])[:800]
                    usage = j.get("usage") or usage
                    for c in j.get("choices") or []:
                        d = c.get("delta") or {}
                        if d.get("content") or d.get("reasoning_content"):
                            n += 1; first = first or time.time()
                            (text if d.get("content") else reason).append(d.get("content") or d.get("reasoning_content"))
                        fin = c.get("finish_reason") or fin
                elif ln.startswith("event:") or ln.startswith("{"):
                    if "error" in ln:
                        err = ln[:800]
                if first and time.time() - first > wall:
                    fin = fin or "wall_stop"; break
    except urllib.error.HTTPError as e:
        err = "HTTP %s %s" % (e.code, e.read().decode("utf-8", errors="replace")[:800])
    except Exception as e:  # noqa: BLE001
        err = "%s: %s" % (type(e).__name__, str(e)[:500])
    dec = (time.time() - first) if first else 0
    r = {"label": label, "chunks": n, "ttft_s": round(first - t0, 1) if first else None, "decode_s": round(dec, 1),
         "chunk_per_s": round(n / dec, 3) if dec > 0 else None, "finish": fin, "usage": usage, "error": err,
         "content_head": "".join(text)[:400], "reasoning_head": "".join(reason)[:200], "content_full": "".join(text)}
    ev("chat_done", **{k: v for k, v in r.items() if k != "content_full"})
    return r


def grab_llama_logs(home, tag):
    lls = sorted(glob.glob(str(home / "**" / "logs" / "**" / "*.log"), recursive=True), key=os.path.getmtime)
    d = O / ("studio_logs_" + tag); d.mkdir(exist_ok=True)
    for p in lls[-12:]:
        try:
            b = Path(p).read_bytes()
            (d / Path(p).name).write_bytes(b if len(b) < 40e6 else b[:10_000_000] + b"\n...[cut]...\n" + b[-25_000_000:])
        except Exception:  # noqa: BLE001
            pass
    return lls


def scan_errors(home):
    pats = re.compile(r"(?i)(cublas_handle|hipMalloc|out of memory|ROCm error|CUDA error|HIP error|abort|Exit -?\d|exit code|signal|"
                      r"GPUs free|manual mode|selected:|--fit|respawn|fit-target|dflash requires|common_fit|layer_inp_dev_alloc|"
                      r"fused DeepSeek|load-mode|Model Memory|page-lock|larger than|failed|projected to use|offloaded|free device memory|mlock|Killed|oom|ggml_.*error|segfault|terminate|Traceback|est\. KV|MTP reserve|GGUF size)")
    hits = []
    for p in [O / "studio_server.log"] + sorted(glob.glob(str(home / "**" / "logs" / "**" / "*.log"), recursive=True)):
        try:
            for ln in Path(p).read_text(encoding="utf-8", errors="replace").splitlines():
                if pats.search(ln):
                    hits.append("%s: %s" % (Path(p).name, ln[-500:]))
        except Exception:  # noqa: BLE001
            pass
    return hits


def main():
    global A, O, LOGF, MON
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--quant", required=True)
    ap.add_argument("--dl-timeout", type=int, default=200, help="minutes")
    ap.add_argument("--req-timeout", type=int, default=3600)
    ap.add_argument("--budget-min", type=int, default=330, help="job wall budget")
    ap.add_argument("--ctx", type=int, default=0, help="max_seq_length sent with the load (0 = Studio auto)")
    ap.add_argument("--n-parallel", type=int, default=0)
    ap.add_argument("--arms", default="", help="JSON file: [{name, overlay (tgz relative to this dir), md5, env}] run in order on one install")
    ap.add_argument("--studio-ref", default="", help="install Studio from this unslothai/unsloth commit (install.sh/.ps1 --local) instead of the release installer")
    ap.add_argument("--keep-resident", choices=["default", "on"], default="default")
    ap.add_argument("--install-first", action="store_true", help="install Studio before the disk gate, then gate with a 6 GB margin")
    A = ap.parse_args()
    O = Path(A.work) / "out"; O.mkdir(parents=True, exist_ok=True)
    LOGF = open(O / "driver.log", "a", encoding="utf-8")
    RES.update({"quant": A.quant, "repo": REPO, "sha": SHA})
    P = preflight(); RES["preflight"] = P; save()
    log("preflight", json.dumps({k: P[k] for k in ("runner", "mem", "gtt", "disks", "host_dsv4_gguf")}, default=str)[:4000])
    need_files = FILES["common"] + FILES[A.quant]
    need = sum(s for _, s, _ in need_files)
    studio_need = 25e9
    home = Path(A.work) / "studio_home"
    rc_inst = None
    if A.install_first:
        pre = max(shutil.disk_usage(c).free for c in (os.environ.get("AMD_CI_WORK") or A.work, os.environ.get("AMD_CI_CACHE_ROOT")) if c and os.path.isdir(c))
        if pre < need + 11e9:
            RES["verdict"] = "NO_FIT_DISK"; RES["disk_choice"] = {"free_gb_before_install": round(pre / 1e9, 1), "need_gb": round((need + 11e9) / 1e9, 1)}
            RES["notes"].append("pre-install gate: %.1f GB free < %.1f GB (files + 8.4 GB measured Studio install + 2.6 GB margin)" % (pre / 1e9, (need + 11e9) / 1e9))
            ev("no_fit_disk", **RES["disk_choice"]); save(); return 0
        rc_inst = install_studio(home); studio_need = 2.5e9
        RES["studio_home_gb"] = round(du_tree(home) / 1e9, 2); log("studio home size GB", RES["studio_home_gb"])
    cands = [c for c in (os.environ.get("AMD_CI_WORK") or A.work, os.environ.get("AMD_CI_CACHE_ROOT")) if c and os.path.isdir(c) and os.access(c, os.W_OK)]
    best = max(((c, shutil.disk_usage(c).free / 1e9) for c in cands), key=lambda x: x[1])
    RES["disk_choice"] = {"path": best[0], "free_gb": round(best[1], 1), "need_gb": round((need + studio_need) / 1e9, 1), "candidates": cands}
    log("disk choice", RES["disk_choice"])
    if best[1] * 1e9 < need + studio_need:
        RES["verdict"] = "NO_FIT_DISK"
        RES["notes"].append("largest writable job filesystem %s has %.1f GB free; %s needs %.1f GB (model+drafter+mmproj) + 25 GB Studio" %
                            (best[0], best[1], A.quant, need / 1e9))
        ev("no_fit_disk", **RES["disk_choice"]); save(); return 0
    models_root = Path(best[0]) / "dsv4_models"
    models_root.mkdir(parents=True, exist_ok=True)
    (Path(A.work) / "out" / "models_root.txt").write_text(str(models_root), encoding="utf-8")
    RES["models_root"] = str(models_root)
    MON = Mon(); MON.start()
    MON.phase = "download+install"
    pats = [f for f, _, _ in need_files]
    res = {}
    th = threading.Thread(target=lambda: res.__setitem__("dl", dl_worker(models_root, pats)))
    th.start()
    # watch download progress
    if rc_inst is None:
        rc_inst = install_studio(home)
        RES["studio_home_gb"] = round(du_tree(home) / 1e9, 2); log("studio home size GB", RES["studio_home_gb"])
    while th.is_alive():
        th.join(60)
        got = du_tree(models_root)
        log("download progress %.1f / %.1f GB" % (got / 1e9, need / 1e9))
    rc, snap, dls = res["dl"]
    RES["download"] = {"rc": rc, "snapshot": snap, "s": round(dls), "gbps": round(need / 1e9 / max(dls, 1), 3)}
    log("download", RES["download"])
    if rc != 0 or not snap:
        RES["verdict"] = "DOWNLOAD_FAILED"; save()
        log((O / "download.log").read_text(encoding="utf-8", errors="replace")[-3000:]); return 0
    snap_sha = Path(snap).name
    sizes = {}
    for f, s, _ in need_files:
        p = Path(snap) / f
        sizes[f] = [os.path.getsize(p) if p.exists() else None, s]
    RES["download"]["snapshot_sha_ok"] = snap_sha == SHA
    RES["download"]["sizes_ok"] = all(a == b for a, b in sizes.values())
    RES["download"]["sizes"] = sizes
    log("snapshot", snap_sha, "sha ok", snap_sha == SHA, "sizes ok", RES["download"]["sizes_ok"])
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    def _h(item):
        f, _, want = item
        h = hashlib.sha256()
        with open(Path(snap) / f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        return f, h.hexdigest(), want
    t_h = time.time()
    with ThreadPoolExecutor(8) as ex:
        hs = list(ex.map(_h, need_files))
    RES["download"]["sha256"] = {f: [g, w] for f, g, w in hs}
    RES["download"]["sha256_ok"] = all(g == w for _, g, w in hs)
    log("sha256 of %d files in %.0f s, all ok: %s" % (len(hs), time.time() - t_h, RES["download"]["sha256_ok"]))
    if not (RES["download"]["sha256_ok"] and RES["download"]["sizes_ok"] and RES["download"]["snapshot_sha_ok"]):
        RES["verdict"] = "MODEL_SHA_MISMATCH"; save(); return 0
    if rc_inst != 0:
        RES["verdict"] = "INSTALL_FAILED"; save()
        log("\n".join(Path(O / "studio_install.log").read_text(encoding="utf-8", errors="replace").splitlines()[-60:])); return 0
    env = dict(os.environ, UNSLOTH_STUDIO_HOME=str(home), HF_HOME=str(models_root), HF_HUB_DISABLE_TELEMETRY="1")
    env.pop("VIRTUAL_ENV", None)
    if A.arms:
        return run_arms(home, env)
    st = Studio(home, env)
    MON.phase = "studio_up"
    st.up()
    try:
        RES["studio_hw"] = {}
        for p in ("/api/system", "/api/system/hardware", "/api/inference/status", "/api/settings/vram-budget"):
            try:
                RES["studio_hw"][p] = st.get(p)
            except Exception as e:  # noqa: BLE001
                RES["studio_hw"][p] = "ERR %s" % e
    except Exception:  # noqa: BLE001
        pass
    try:
        RES["model_memory_before"] = st.get("/api/settings/model-memory")
        if A.keep_resident == "on":
            RES["model_memory_set"] = http(st.base + "/api/settings/model-memory", {"keep_resident": True}, token=st.token, method="PUT")
        RES["model_memory_at_load"] = st.get("/api/settings/model-memory")
        log("model-memory", RES["model_memory_at_load"])
    except Exception as e:  # noqa: BLE001
        RES["model_memory_err"] = "%s: %s" % (type(e).__name__, e); log("model-memory error", e)
    save()
    MON.phase = "load"
    payload = {"model_path": REPO, "gguf_variant": A.quant}
    if A.ctx:
        payload["max_seq_length"] = A.ctx
    if A.n_parallel:
        payload["n_parallel"] = A.n_parallel
    RES["load_payload"] = payload
    t0 = time.time(); reply = None
    try:
        reply = st.post("/api/inference/load", payload, timeout=A.req_timeout * 2)
    except urllib.error.HTTPError as e:
        reply = {"error": "HTTP %s %s" % (e.code, e.read().decode("utf-8", errors="replace")[:1500])}
    except Exception as e:  # noqa: BLE001
        reply = {"error": "%s: %s" % (type(e).__name__, e)}
    status = {}
    for _ in range(600):
        try:
            status = st.get("/api/inference/status")
        except Exception:  # noqa: BLE001
            status = {}
        if status.get("loaded") or not status.get("loading"):
            break
        time.sleep(5)
    RES["load"] = {"s": round(time.time() - t0), "reply": reply, "status": status}
    ev("load_done", s=round(time.time() - t0), error=(reply or {}).get("error") or (reply or {}).get("detail"), loaded=status.get("loaded"))
    model = status.get("loaded")[0] if isinstance(status.get("loaded"), list) and status.get("loaded") else REPO
    if status.get("loaded"):
        MON.phase = "chat3"
        msgs = []; turns = []
        for i, q in enumerate(["Hi! In two sentences, what is a mixture-of-experts language model?",
                               "Give me three concrete pros and three cons of running one on a 128 GB unified-memory laptop.",
                               "Now summarize our conversation so far in one short paragraph."]):
            msgs.append({"role": "user", "content": q})
            r = chat(st, model, msgs, 768, 900, "turn%d" % (i + 1))
            turns.append({k: v for k, v in r.items() if k != "content_full"})
            msgs.append({"role": "assistant", "content": r["content_full"] or "(no answer)"})
            if r["error"]:
                break
        RES["chat3"] = turns; save()
        MON.phase = "prompt16k"
        fill = (HERE / "fill16k.txt").read_text(encoding="utf-8")
        RES["p16k"] = chat(st, model, [{"role": "user", "content": fill + "\n\nSummarize the text above in detail, section by section."}], 1024, 900, "p16k")
        RES["p16k"].pop("content_full", None); save()
        MON.phase = "decode5min"
        dec = []; tot = 0.0
        while tot < 300 and (time.time() - T0) < (A.budget_min - 25) * 60:
            r = chat(st, model, [{"role": "user", "content": "Write a very long, detailed technical essay (at least 6000 words) on the history of numerical "
                                                             "linear algebra, with many sections, examples and equations."}],
                     16384, 300 - tot, "decode%d" % len(dec))
            r.pop("content_full", None); dec.append(r); tot += r["decode_s"] or 0
            if r["error"] or not r["chunks"]:
                break
        RES["decode"] = dec; save()
        try:
            RES["status_after"] = st.get("/api/inference/status")
        except Exception as e:  # noqa: BLE001
            RES["status_after"] = "ERR %s" % e
    MON.phase = "done"
    time.sleep(5)
    RES["spawns"] = [{"pid": k[0], **v} for k, v in MON.seen.items()]
    RES["peak"] = {k: (round(v / 2**30, 2)) for k, v in MON.peak.items()}
    RES["phase_peak"] = {ph: {k: round(v / 2**30, 2) for k, v in d.items()} for ph, d in MON.phase_peak.items()}
    RES["mem_series_cols"] = ["t", "phase", "sys_used_mib", "avail_mib", "swap_used_mib", "gtt_used_mib", "vram_used_mib", "llama_rss_mib"]
    RES["mem_series"] = MON.series
    RES["log_hits"] = scan_errors(home)[-400:]
    if not WIN:
        RES["kernel_oom"] = run(["bash", "-c", "(dmesg -T 2>&1 | grep -i -E 'oom|killed process|out of memory' | tail -40; "
                                               "journalctl -k --since '-6h' --no-pager 2>&1 | grep -i -E 'oom|killed process|out of memory' | tail -40) 2>&1"])[1][-6000:]
    else:
        RES["kernel_oom"] = run(["powershell", "-NoProfile", "-Command", "Get-WinEvent -FilterHashtable @{LogName='System'; Id=2004; StartTime=(Get-Date).AddHours(-6)} "
                                 "-ErrorAction SilentlyContinue | Select -First 20 | Format-List TimeCreated,Message | Out-String -Width 300"])[1][-6000:]
    RES["llama_logs"] = grab_llama_logs(home, A.quant)
    crashed = any(v.get("gone") and v.get("phase") not in ("done",) for v in MON.seen.values()) or \
        any(re.search(r"(?i)(cublas_handle|out of memory|ROCm error|abort)", h) for h in RES["log_hits"])
    RES["verdict"] = "CRASH" if crashed else ("CLEAN" if status.get("loaded") and not any(
        (t or {}).get("error") for t in (RES.get("chat3") or []) + [RES.get("p16k") or {}] + (RES.get("decode") or [])) else "LOAD_OR_CHAT_FAILED")
    log("VERDICT", RES["verdict"], "peak GiB", RES["peak"])
    save()
    try:
        st.post("/api/inference/unload", {"model_path": model}, timeout=300)
    except Exception:  # noqa: BLE001
        pass
    MON.stop = True
    try:
        if WIN:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(st.proc.pid)], capture_output=True)
        else:
            os.killpg(st.proc.pid, 9)
    except Exception:  # noqa: BLE001
        pass
    return 0


def studio_pkg_dir(home):
    """Directory holding the `studio` package the installed Studio imports (site-packages or the --local source tree)."""
    cands = [home / "unsloth_studio" / "bin" / "python", home / "unsloth_studio" / "Scripts" / "python.exe"]
    cands += [Path(p).parent / ("Scripts/python.exe" if WIN else "bin/python") for p in glob.glob(str(home / "**" / "pyvenv.cfg"), recursive=True)]
    out = ""
    for py in cands:
        if not py.exists():
            continue
        rc, out = run([str(py), "-c", "import importlib.util as u; s=u.find_spec('studio'); print('SPEC', list(s.submodule_search_locations)[0])"])
        m = re.search(r"SPEC (.+)", out)
        if m:
            return Path(m.group(1).strip()).parent
    raise RuntimeError("cannot locate studio package: %s %s" % ([str(c) for c in cands], out[-600:]))


def stop_studio(st):
    try:
        if WIN:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(st.proc.pid)], capture_output=True)
        else:
            os.killpg(st.proc.pid, 9)
    except Exception:  # noqa: BLE001
        pass
    import psutil
    for p in psutil.process_iter(["pid", "name"]):
        if (p.info.get("name") or "").lower().startswith("llama-server"):
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass
    time.sleep(10)


def copy_retry(f, t):
    """copy2 that waits for Windows to release a file still mapped by a dying llama-server (WinError 32)."""
    import psutil
    for i in range(60):
        try:
            shutil.copy2(f, t); return
        except PermissionError:
            for p in psutil.process_iter(["pid", "name", "exe"]):
                try:
                    if (p.info.get("name") or "").lower().startswith("llama-server") or "llama.cpp" in (p.info.get("exe") or ""):
                        p.kill()
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(3)
    shutil.copy2(f, t)


def swap_llama_bin(home, which):
    """Copy a llama.cpp build over Studio's installed llama.cpp ("prebuilt" restores the original). Every file of the build overwrites each
    same-named file under <home>/llama.cpp (symlinks followed); files Studio lacks go beside its libggml-base."""
    exe = "llama-server.exe" if WIN else "llama-server"
    root = home / "llama.cpp"
    hits = sorted(glob.glob(str(root / "**" / exe), recursive=True), key=len)
    if not hits:
        raise RuntimeError("no Studio llama-server under %s" % home)
    base = sorted(glob.glob(str(root / "**" / ("ggml-base.dll" if WIN else "libggml-base.so*")), recursive=True), key=len)
    libdir = Path(base[0]).parent if base else Path(hits[0]).parent
    bak = Path(A.work) / "prebuilt_llama"
    if not bak.exists():
        shutil.copytree(root, bak, symlinks=True)
    if which == "prebuilt":
        for f in bak.rglob("*"):
            if f.is_file() and not f.is_symlink():
                t = root / f.relative_to(bak)
                if t.exists() and not t.is_symlink():
                    copy_retry(f, t)
        src = bak; n = -1
    else:
        src = Path(os.path.expandvars(which)); n = 0
        index = {}
        for t in root.rglob("*"):
            if (t.is_file() or t.is_symlink()) and not t.is_dir():
                index.setdefault(t.name, []).append(t)
        for f in src.iterdir():
            if not f.is_file():
                continue
            targets = [t for t in index.get(f.name, []) if not t.is_symlink()] or ([] if index.get(f.name) else [libdir / f.name])
            if index.get(f.name) and not targets:  # only symlinks carry this name: write through them
                targets = [Path(os.path.realpath(index[f.name][0]))]
            for t in targets:
                copy_retry(f, t); n += 1
    env = dict(os.environ)
    if not WIN:
        env["LD_LIBRARY_PATH"] = str(libdir) + ":" + env.get("LD_LIBRARY_PATH", "")
    ver = run([hits[0], "--version"], timeout=60, env=env)[1].strip()[-400:]
    return {"exe": hits[0], "libdir": str(libdir), "src": str(src), "copied": n, "version": ver}


PARITY_PROMPTS = ["The three laws of thermodynamics are", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
                  "Translate to French: The weather is nice today and we are going to the beach."]


def studio_warm(port, key, tag):
    """r14 gate harness rule: Studio's _warm_moe_cache request (studio_warmup.py) after load, before any timed request."""
    a = [sys.executable, str(HERE / "studio_warmup.py"), "http://127.0.0.1:%d" % port, "--timeout", "600", "--log", str(O / ("warmup_%s.log" % tag))]
    if key:
        a += ["--api-key", key]
    try:
        r = subprocess.run(a, capture_output=True, text=True, encoding="utf-8", timeout=900)
        log("studio warmup", tag, (r.stdout or r.stderr).strip()[-300:])
    except Exception as e:  # noqa: BLE001
        log("studio warmup failed", tag, e)


def bench2(port, key=None, reps=1):
    """Two direct llama-server /completion requests: a short prompt, then ~2k tokens; 32 tokens out each. Returns timings."""
    base = "http://127.0.0.1:%d" % port
    fill = (HERE / "fill16k.txt").read_text(encoding="utf-8")
    out = []
    for rep_i in range(reps):
      for label, prompt, npred in (("d0", "Hello! Briefly, what is a mixture-of-experts model?", 128), ("p4k", fill[:18000] + "\n\nSummarize the text above.", 32)):
        label = "%s_r%d" % (label, rep_i + 1)
        t0 = time.time()
        try:
            r = http(base + "/completion", {"prompt": prompt, "n_predict": npred, "temperature": 0, "top_k": 1, "cache_prompt": False, "id_slot": 0}, token=key, timeout=1800)
            tm = r.get("timings") or {}
            out.append({"req": label, "n_prompt": tm.get("prompt_n"), "pp_tps": tm.get("prompt_per_second"), "n_pred": tm.get("predicted_n"),
                        "tg_tps": tm.get("predicted_per_second"), "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
                        "content": (r.get("content") or "")[:600], "wall": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            out.append({"req": label, "error": "%s: %s" % (type(e).__name__, str(e)[:300]), "wall": round(time.time() - t0, 1)})
    for i, (q, nodraft) in enumerate([(q, False) for q in PARITY_PROMPTS] + [(q, True) for q in PARITY_PROMPTS]):
        t0 = time.time()
        body = {"prompt": q, "n_predict": 128, "temperature": 0, "top_k": 1, "cache_prompt": False, "id_slot": 0, "n_probs": 2, "seed": 1}
        if nodraft:
            body["speculative.n_max"] = 0
        try:
            r = http(base + "/completion", body, token=key, timeout=1800)
            probs = r.get("completion_probabilities") or []
            toks = []
            for pr in probs:
                top = pr.get("top_logprobs") or pr.get("top_probs") or pr.get("probs") or []
                toks.append({"id": pr.get("id"), "tok": pr.get("token"), "lp": pr.get("logprob", pr.get("prob")),
                             "top": [[t.get("id"), t.get("token"), t.get("logprob", t.get("prob"))] for t in top[:2]]})
            out.append({"req": ("parity%d_nodraft" % (i - 3)) if nodraft else ("parity%d" % i), "draft_n": (r.get("timings") or {}).get("draft_n"), "content": r.get("content"), "tokens": toks, "tg_tps": (r.get("timings") or {}).get("predicted_per_second"),
                        "wall": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            out.append({"req": "parity%d" % i, "error": "%s: %s" % (type(e).__name__, str(e)[:300])})
    log("bench2", port, json.dumps([{k: v for k, v in o.items() if k != "tokens"} for o in out])[:800])
    return out


def studio_server_bench(R):
    """bench2 against the llama-server Studio left running on Vulkan, if any."""
    import psutil
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        if (p.info.get("name") or "").startswith("llama-server"):
            a = p.info.get("cmdline") or []
            if "--port" not in a:
                continue
            R["bench_server_argv"] = a
            key = None
            if "--api-key-file" in a:
                try:
                    key = Path(a[a.index("--api-key-file") + 1]).read_text(encoding="utf-8").strip().splitlines()[0]
                except Exception:  # noqa: BLE001
                    key = None
            R["bench_on_vulkan"] = "Vulkan0" in a and "none" not in a
            if R["spec"].get("bench_vulkan_only") and not R["bench_on_vulkan"]:
                return "skipped: Studio's server is not on Vulkan"
            studio_warm(int(a[a.index("--port") + 1]), key, R["spec"]["name"] + "_studio")
            return bench2(int(a[a.index("--port") + 1]), key, reps=int(R["spec"].get("bench_reps", 1)))
    return None


RAW_TEMPLATE = {}


def raw_arm(name, arm, R, home):
    """Run this arm's first Vulkan argv (else the first arm's) straight against the installed (swapped) llama-server, without Studio:
    exit code and first error lines within 300 s (a server that comes up is stopped)."""
    exe = "llama-server.exe" if WIN else "llama-server"
    vk = [sp.get("argv") for sp in R.get("spawns") or [] if sp.get("argv") and "Vulkan0" in sp.get("argv")]
    if vk and "argv" not in RAW_TEMPLATE:
        RAW_TEMPLATE["argv"] = vk[0]
    argv = list(vk[0] if vk else RAW_TEMPLATE.get("argv") or [])
    R["studio_used_vulkan"] = bool(vk)
    if not argv:
        R["raw"] = "no Vulkan argv captured"; return
    real = sorted(glob.glob(str(home / "llama.cpp" / "**" / (exe + ".real" if (arm.get("strip_args") and not WIN) else exe)), recursive=True), key=len)
    real = [p for p in real if p.endswith(exe)] or sorted(glob.glob(str(home / "llama.cpp" / "**" / exe), recursive=True), key=len)
    argv[0] = real[0]
    for flag in arm.get("strip_args") or []:
        argv = [a for a in argv if a != flag]
    if "--api-key-file" in argv:
        i = argv.index("--api-key-file"); del argv[i:i + 2]
    if "--port" in argv:
        s_ = socket.socket(); s_.bind(("127.0.0.1", 0)); argv[argv.index("--port") + 1] = str(s_.getsockname()[1]); s_.close()
    env = dict(os.environ, **(arm.get("env") or {}))
    if not WIN:
        env["LD_LIBRARY_PATH"] = os.path.dirname(real[0]) + ":" + os.path.dirname(os.path.realpath(real[0])) + ":" + env.get("LD_LIBRARY_PATH", "")
    lp = O / ("raw_%s.log" % name)
    t0 = time.time(); rc = None
    with open(lp, "w", encoding="utf-8") as fh:
        pr = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=A.work)
        while time.time() - t0 < 900:
            rc = pr.poll()
            if rc is not None:
                break
            try:
                if "server is listening" in lp.read_text(encoding="utf-8", errors="replace"):
                    if arm.get("bench2") and not R.get("bench_on_vulkan"):
                        MON.phase = name + ":raw_bench2"
                        studio_warm(int(argv[argv.index("--port") + 1]), None, name + "_raw")
                        R["bench2_raw"] = bench2(int(argv[argv.index("--port") + 1]))
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2)
        if rc is None:
            pr.kill(); pr.wait(); rc = "running (stopped by harness)"
    txt = lp.read_text(encoding="utf-8", errors="replace").splitlines()
    errs = [l[-300:] for l in txt if re.search(r"(?i)(error|abort|failed|cannot|SET_ROWS|pre-allocated|GGML_ASSERT|listening|system memory)", l)][:16]
    R["raw_kv_lines"] = [l[-300:] for l in txt if re.search(r"(?i)(KV buffer|kv_cache|cache_k|cache_v|stream|system memory|cannot be written|host fallback|n_ctx_seq|n_ctx_slot|n_ctx  |slot .*n_ctx)", l)][:40]
    R["raw"] = {"rc": rc, "s": round(time.time() - t0), "argv": argv, "first_errors": errs, "log": lp.name}
    log("raw", name, "rc", rc, errs[:3])


def run_arms(home, env):
    import hashlib, tarfile
    arms = json.loads((HERE / A.arms).read_text(encoding="utf-8"))
    RES["arms"] = {}
    try:
        pkg = studio_pkg_dir(home)
    except Exception as e:  # noqa: BLE001
        if any(a.get("overlay") or a.get("md5") for a in arms):
            raise
        pkg = None; RES["studio_pkg_dir_err"] = str(e)[:800]
    RES["studio_pkg_dir"] = str(pkg)
    log("studio package parent", pkg)
    for arm in arms:
        name = arm["name"]; R = {"spec": arm}; RES["arms"][name] = R
        left = A.budget_min * 60 - (time.time() - T0)
        if left < 20 * 60:
            R["skipped"] = "budget (%.0f s left)" % left; save(); continue
        if arm.get("overlay"):
            with tarfile.open(HERE / arm["overlay"]) as tf:
                tf.extractall(pkg)
        lp = pkg / "studio" / "backend" / "core" / "inference" / "llama_cpp.py" if pkg else None
        R["llama_cpp_md5"] = hashlib.md5(lp.read_bytes()).hexdigest() if lp and lp.exists() else None
        R["md5_ok"] = (R["llama_cpp_md5"] == arm.get("md5")) if arm.get("md5") else None
        log("arm", name, "llama_cpp.py md5", R["llama_cpp_md5"], "ok", R["md5_ok"])
        if arm.get("md5") and not R["md5_ok"]:
            R["error"] = "overlay md5 mismatch"; save(); continue
        if arm.get("wait_file"):
            wf = Path(os.path.expandvars(arm["wait_file"])); tw = time.time()
            while not wf.exists() and time.time() - tw < float(arm.get("wait_max_s", 7200)) and A.budget_min * 60 - (time.time() - T0) > 25 * 60:
                time.sleep(30)
            R["wait_file_s"] = round(time.time() - tw)
            if not wf.exists():
                R["error"] = "wait_file %s never appeared" % wf; log("arm", name, R["error"]); save(); continue
            R["wait_file_text"] = wf.read_text(encoding="utf-8", errors="replace")[:2000]
            log("arm", name, "wait_file ok after", R["wait_file_s"], "s", R["wait_file_text"][:300])
        if arm.get("llama_bin"):
            R["llama_bin"] = swap_llama_bin(home, arm["llama_bin"])
            log("arm", name, "llama bin", R["llama_bin"])
        wrapped = None
        if arm.get("strip_args") and not WIN:
            exe = Path(R.get("llama_bin", {}).get("exe") or sorted(glob.glob(str(home / "llama.cpp" / "**" / "llama-server"), recursive=True), key=len)[0])
            real = exe.with_name("llama-server.real")
            if not real.exists():
                shutil.move(str(exe), str(real))
            drop = " ".join(arm["strip_args"])
            exe.write_text("#!/bin/bash\n# dsv4 harness: drop %s from Studio's argv\nargs=()\nfor a in \"$@\"; do case \" %s \" in *\" $a \"*) ;; *) args+=(\"$a\");; esac; done\n"
                           "exec \"$(dirname \"$0\")/llama-server.real\" \"${args[@]}\"\n" % (drop, drop), encoding="utf-8")
            exe.chmod(0o755); wrapped = (exe, real); R["strip_args"] = arm["strip_args"]
            log("arm", name, "wrapper drops", drop)
        R["t_start_local"] = time.strftime("%m/%d/%Y %H:%M:%S")
        e2 = dict(env, **(arm.get("env") or {}))
        st = Studio(home, e2); st.logp = O / ("studio_server_%s.log" % name)
        MON.phase = name + ":up"
        t_arm = time.time(); n_spawn0 = len(MON.seen)
        try:
            st.up()
            if A.keep_resident == "on":
                http(st.base + "/api/settings/model-memory", {"keep_resident": True}, token=st.token, method="PUT")
            R["model_memory"] = st.get("/api/settings/model-memory")
            MON.phase = name + ":load"
            payload = {"model_path": REPO, "gguf_variant": A.quant}
            if arm.get("ctx") or A.ctx:
                payload["max_seq_length"] = arm.get("ctx") or A.ctx
            if A.n_parallel:
                payload["n_parallel"] = A.n_parallel
            R["payload"] = payload
            t0 = time.time()
            try:
                reply = st.post("/api/inference/load", payload, timeout=A.req_timeout * 2)
            except urllib.error.HTTPError as e:
                reply = {"error": "HTTP %s %s" % (e.code, e.read().decode("utf-8", errors="replace")[:1500])}
            except Exception as e:  # noqa: BLE001
                reply = {"error": "%s: %s" % (type(e).__name__, e)}
            status = {}
            for _ in range(600):
                try:
                    status = st.get("/api/inference/status")
                except Exception:  # noqa: BLE001
                    status = {}
                if status.get("loaded") or not status.get("loading"):
                    break
                time.sleep(5)
            R["load"] = {"s": round(time.time() - t0), "error": reply.get("error") or reply.get("detail"),
                         "context_length": reply.get("context_length"), "status": {k: status.get(k) for k in ("loaded", "context_length", "memory_warning", "notice", "gguf_variant")}}
            ev("arm_load", arm=name, **{k: v for k, v in R["load"].items() if k != "status"})
            model = status.get("loaded")[0] if status.get("loaded") else REPO
            R["fallback_lines"] = [h for h in scan_errors(home) if re.search(r"(?i)(hard-crashed|retrying|fell back|loaded successfully on CPU|GPU acceleration is disabled|exited with code)", h)][-20:]
            if status.get("loaded") and arm.get("bench2"):
                MON.phase = name + ":chat1"
                r = chat(st, model, [{"role": "user", "content": "Hi! In two sentences, what is a mixture-of-experts language model?"}], 1024, 400,
                         name + ":chat1", extra={"temperature": 0, "top_k": 1}); r.pop("content_full", None); R["chat1"] = r
                MON.phase = name + ":bench2"
                R["bench2_studio"] = studio_server_bench(R)
            elif status.get("loaded") and arm.get("load_only"):
                R["note"] = "load_only arm: chats skipped"
            elif status.get("loaded"):
                MON.phase = name + ":p16k"
                fill = (HERE / "fill16k.txt").read_text(encoding="utf-8")
                r = chat(st, model, [{"role": "user", "content": fill + "\n\nSummarize the text above in detail, section by section."}], 512, 600, name + ":p16k")
                r.pop("content_full", None); R["p16k"] = r
                MON.phase = name + ":chat3"
                msgs = []; R["chat3"] = []
                for i, q in enumerate(["Hi! In two sentences, what is a mixture-of-experts language model?",
                                       "Give me three concrete pros and three cons of running one on a 128 GB unified-memory laptop.",
                                       "Now summarize our conversation so far in one short paragraph."]):
                    msgs.append({"role": "user", "content": q})
                    r = chat(st, model, msgs, 512, 600, "%s:turn%d" % (name, i + 1))
                    msgs.append({"role": "assistant", "content": r.pop("content_full") or "(no answer)"}); R["chat3"].append(r)
                    if r["error"]:
                        break
                MON.phase = name + ":decode"
                cap = max(0, min(arm.get("decode_s", 120), A.budget_min * 60 - (time.time() - T0) - 15 * 60))
                if cap > 30:
                    r = chat(st, model, [{"role": "user", "content": "Write a very long, detailed technical essay on the history of numerical linear algebra."}],
                             16384, cap, name + ":decode"); r.pop("content_full", None); R["decode"] = r
        except Exception as e:  # noqa: BLE001
            import traceback
            R["fatal"] = traceback.format_exc()[-3000:]; log("arm fatal", name, R["fatal"])
        R["t_end_local"] = time.strftime("%m/%d/%Y %H:%M:%S")
        if wrapped:
            wrapped[0].unlink(); shutil.move(str(wrapped[1]), str(wrapped[0]))
        R["spawns"] = [{"pid": k[0], **v} for k, v in list(MON.seen.items())[n_spawn0:]]
        R["phase_peak"] = {ph: {k: round(v / 2**30, 2) for k, v in d.items()} for ph, d in MON.phase_peak.items() if ph.startswith(name + ":")}
        R["log_hits"] = [h for h in scan_errors(home) if True][-300:]
        R["crashed"] = any(sp.get("gone") and sp.get("phase", "").startswith(name) for sp in R["spawns"])
        kv = []
        for lf in sorted(glob.glob(str(home / "logs" / "llama-server" / "*.log")), key=os.path.getmtime):
            if os.path.getmtime(lf) >= t_arm - 5:
                for l in Path(lf).read_text(encoding="utf-8", errors="replace").splitlines():
                    if re.search(r"(?i)(DSV4|shared by all sequences|KV buffer|llama_kv_cache|cannot be written|system memory|host fallback|SET_ROWS|pre-allocated|exited|abort|offloaded [0-9]+/|n_ctx_seq|n_ctx_slot|new slot)", l):
                        kv.append("%s: %s" % (Path(lf).name[-40:], l[-260:]))
        R["studio_kv_lines"] = kv[:250]
        save()
        stop_studio(st)
        if (arm.get("load_only") or arm.get("bench2")) and not arm.get("no_raw"):
            try:
                raw_arm(name, arm, R, home)
            except Exception as e:  # noqa: BLE001
                R["raw_error"] = "%s: %s" % (type(e).__name__, e)
            save()
        d = O / ("studio_logs_" + name); d.mkdir(exist_ok=True)
        for p in glob.glob(str(home / "**" / "logs" / "**" / "*.log"), recursive=True):
            if os.path.getmtime(p) >= t_arm - 5:
                try:
                    shutil.copy(p, d / Path(p).name)
                except Exception:  # noqa: BLE001
                    pass
        log("arm done", name, "crashed", R["crashed"], "load", R.get("load", {}).get("context_length"))
    MON.phase = "done"
    RES["peak"] = {k: round(v / 2**30, 2) for k, v in MON.peak.items()}
    RES["mem_series_cols"] = ["t", "phase", "sys_used_mib", "avail_mib", "swap_used_mib", "gtt_used_mib", "vram_used_mib", "llama_rss_mib"]
    RES["mem_series"] = MON.series
    if not WIN:
        RES["kernel_oom"] = run(["bash", "-c", "(dmesg -T 2>&1 | grep -i -E 'oom|killed process|out of memory' | tail -40; "
                                               "journalctl -k --since '-6h' --no-pager 2>&1 | grep -i -E 'oom|killed process|out of memory' | tail -40) 2>&1"])[1][-6000:]
    RES["verdict"] = "ARMS_DONE"
    MON.stop = True
    save()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        import traceback
        RES["fatal"] = traceback.format_exc()
        log("FATAL", traceback.format_exc())
        if MON:
            RES["peak"] = {k: round(v / 2**30, 2) for k, v in MON.peak.items()}
            RES["spawns"] = [{"pid": k[0], **v} for k, v in MON.seen.items()]
            RES["mem_series"] = MON.series
        save()
        sys.exit(0)
