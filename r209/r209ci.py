#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r209ci.py: o1 r159, QUEUE_VERIFY row 209 (g15 r26 26d-linux-rocm-apu-carveout-spill, UNSLOTH_LINUX_ROCM_APU_SPILL=1) on one
AMD CI gfx1151 (Strix Halo, Radeon 8060S) Linux runner.

Question: with Studio main 9c3984d605 (#24612 ROCm default + #24622 no managed memory) planning on the runner's REAL probes, does
main fall back to mmap where a pinned (--load-mode none) load fits, and does 26d's pinned plan load, decode the same text and
(timing lane) decode faster?
Arms: M = main tree; F = main + 26d with o1 r159's fix (26d-fix.r159.patch), switch on; O = g15's original 26d (26d-orig.patch),
switch on (launched only when its argv differs from F's); M_aa = main again. Capture-only controls (once): Fo = fix tree with the
switch unset (must equal M), Ms = main tree with the switch set (must equal M: main has no such code), M_nt = main with torch
hidden (chat-only install; informational).
Every launch re-runs Studio's planner first (cap209ci.py, a fresh process: the engagement WARN "Linux ROCm APU carve-out spill:"
and the "Load mode:" verdict are per launch, not a one-shot inside a --fit probe; the runner plan is --fit off), then starts the
shipped r14.2 ROCm gfx1151 llama-server with exactly that argv (only -m / --port / --host / --alias / --api-key-file /
--slot-save-path / --video-ffmpeg-dir are replaced) and Studio's child env, records the load mode llama.cpp used
("load_tensors: ... (load_mode = X)"), its buffer lines, RSS / GTT / MemAvailable (1 s sampler), and greedy text.
Modes: shared (2 rounds M F M_aa rotated; d0 + chat; md5 gate) | timing (ABBA x3 M/F; d0 + chat + pp8k; A/A band).
Inputs (public, no token): unslothai/llama.cpp release b13171-mix-036ab38 app tarball (sha = GitHub digest), unslothai/unsloth @
9c3984d605 (git fetch, public), unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d UD-Q4_K_XL + mmproj-F16 (sha = LFS oid).
  python -u r209ci.py --work DIR --py VENV_PY [--mode shared|timing] [--budget-min 70]
  dry run: --bin-dir D --model-dir D --trees main=P,orig=P,fix=P [--fake-apu JSON] (cap209ci.py --fake-apu: dry only)
Exit 0 = status written; 3 = VOID before any launch."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tarfile, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
for k in [k for k in os.environ if k.startswith(("GGML_", "LLAMA_ARG_", "UNSLOTH_"))]:
    os.environ.pop(k)
os.environ.setdefault("QB_NDEC", "256"); os.environ.setdefault("QB_CHAT_N", "128")
import qbench  # noqa: E402

TAG = "b13171-mix-036ab38"
SHIP = ("https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-linux-x64-rocm-gfx1151.tar.gz" % (TAG, TAG),
        "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b")
STUDIO_REPO, STUDIO_SHA = "https://github.com/unslothai/unsloth", "9c3984d605acf9ae29470ceb6ac65105bc6bb571"
PATCHES = {"26d-orig.patch": None, "26d-fix.r159.patch": None}  # sha256 from SHA256SUMS
HF = "https://huggingface.co/%s/resolve/%s/%s"
REPO, REV = "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
MFILES = [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
          ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
          ("mmproj-F16.gguf", "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6")]
SW = "UNSLOTH_LINUX_ROCM_APU_SPILL"
DROP = {"-m": 1, "--model": 1, "--port": 1, "--host": 1, "--alias": 1, "--slot-save-path": 1, "--api-key-file": 1, "--api-key": 1,
        "--video-ffmpeg-dir": 1}
EX = {"chat_template_kwargs": {"enable_thinking": False}}
PORT = int(os.environ.get("R209_PORT", "18491"))
MEM_GATE_MIB = int(os.environ.get("R209_MEM_GATE_MIB", str(100 * 1024)))  # MemAvailable before a launch (runner: 124723)
GTT_GATE_MIB = int(os.environ.get("R209_GTT_GATE_MIB", str(8 * 1024)))    # GTT in use before a launch (someone else's load)
STARVE_MIB = int(os.environ.get("R209_STARVE_MIB", "4096"))                # kill the server below this MemAvailable
OUT = None
T0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), "[%5.1f min]" % ((time.time() - T0) / 60), *a, flush=True)


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return True, "have"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    croot = os.environ.get("AMD_CI_CACHE_ROOT")
    cf = os.path.join(croot, "f3models", sha[:16] + "_" + os.path.basename(dest)) if croot else None
    if cf and os.path.exists(cf + ".ok"):
        try:
            try:
                os.link(cf, dest)
            except OSError:
                shutil.copyfile(cf, dest)
            open(dest + ".ok", "w").close()
            return True, "CACHE_HIT"
        except Exception as e:  # noqa: BLE001
            log("cache read failed", e)
    last = None
    for _ in range(6):
        try:
            h = hashlib.sha256(); n = 0
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD got %s" % h.hexdigest(); continue
            open(dest + ".ok", "w").close()
            if cf and n > 1e9:
                try:
                    os.makedirs(os.path.dirname(cf), exist_ok=True)
                    if shutil.disk_usage(os.path.dirname(cf)).free > n + 80 * 2 ** 30:
                        try:
                            os.link(dest, cf)
                        except OSError:
                            shutil.copyfile(dest, cf)
                        open(cf + ".ok", "w").close()
                except Exception as e:  # noqa: BLE001
                    log("cache write failed", e)
            return True, "fetched %d MB" % (n >> 20)
        except Exception as e:  # noqa: BLE001
            last = repr(e)[:200]; time.sleep(10)
    return False, last


def sh(cmd, logf, env=None, timeout=None, cwd=None):
    with open(logf, "a", encoding="utf-8") as lf:
        lf.write("$ %s\n" % " ".join(cmd)); lf.flush()
        try:
            return subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=timeout, cwd=cwd).returncode
        except (OSError, subprocess.TimeoutExpired) as e:
            lf.write("ERR %s\n" % e); return 127


# ------------------------------------------------------------------ host facts
def _rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None


def meminfo():
    out = {}
    for ln in (_rd("/proc/meminfo") or "").splitlines():
        k, _, v = ln.partition(":")
        if k in ("MemTotal", "MemAvailable", "MemFree", "Cached", "Unevictable", "Mlocked", "Shmem", "Active(file)", "Inactive(file)"):
            out[k] = int(v.split()[0]) // 1024
    return out


def drm():
    rows = []
    root = "/sys/class/drm"
    for e in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if not re.fullmatch(r"card\d+", e):
            continue
        d = os.path.join(root, e, "device")
        if (_rd(os.path.join(d, "vendor")) or "").lower() != "0x1002":
            continue
        r = {"card": e}
        for k in ("mem_info_vram_total", "mem_info_vram_used", "mem_info_vis_vram_total", "mem_info_gtt_total", "mem_info_gtt_used"):
            v = _rd(os.path.join(d, k))
            r[k + "_mib"] = int(v) >> 20 if v and v.isdigit() else None
        rows.append(r)
    return rows


def hw_probe(py):
    hw = {"uname": " ".join(os.uname()), "meminfo_mib": meminfo(), "drm": drm(),
          "ttm_pages_limit": _rd("/sys/module/ttm/parameters/pages_limit"), "amdgpu_gttsize": _rd("/sys/module/amdgpu/parameters/gttsize"),
          "kfd_banks": []}
    kt = "/sys/class/kfd/kfd/topology/nodes"
    for n in sorted(os.listdir(kt)) if os.path.isdir(kt) else []:
        props = _rd(os.path.join(kt, n, "properties")) or ""
        if "gfx_target_version" not in props or re.search(r"gfx_target_version 0\b", props):
            continue
        mb = os.path.join(kt, n, "mem_banks")
        for b in sorted(os.listdir(mb)) if os.path.isdir(mb) else []:
            p = dict(ln.split(None, 1) for ln in (_rd(os.path.join(mb, b, "properties")) or "").splitlines() if " " in ln)
            hw["kfd_banks"].append({"node": n, "bank": b, "heap_type": p.get("heap_type"),
                                    "size_mib": int(p.get("size_in_bytes", "0")) >> 20})
        m = re.search(r"gfx_target_version (\d+)", props)
        hw.setdefault("gfx_target_version", m.group(1) if m else None)
    try:
        ri = subprocess.run([shutil.which("rocminfo") or "/opt/rocm/bin/rocminfo"], capture_output=True, text=True, timeout=60).stdout
        hw["rocminfo_gfx1151"] = "gfx1151" in ri
        hw["rocminfo_pool_sizes"] = re.findall(r"Size:\s+(\d+)\(0x[0-9a-f]+\) KB", ri)[:8]
    except Exception as e:  # noqa: BLE001
        hw["rocminfo_gfx1151"] = None; hw["rocminfo_err"] = repr(e)[:160]
    code = ("import json, torch\nr = {'torch': torch.__version__, 'hip': torch.version.hip, 'avail': torch.cuda.is_available()}\n"
            "if r['avail']:\n p = torch.cuda.get_device_properties(0); f, t = torch.cuda.mem_get_info(0)\n"
            " r.update(name=p.name, arch=getattr(p, 'gcnArchName', None), total_mib=p.total_memory >> 20, free_mib=f >> 20,"
            " integrated=getattr(p, 'is_integrated', None))\nprint(json.dumps(r))")
    try:
        hw["torch"] = json.loads(subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=300).stdout.strip().splitlines()[-1])
    except Exception as e:  # noqa: BLE001
        hw["torch"] = {"err": repr(e)[:200]}
    vt = (hw["drm"][0].get("mem_info_vram_total_mib") if hw["drm"] else None)
    ttm = int(hw["ttm_pages_limit"]) * 4096 >> 20 if (hw["ttm_pages_limit"] or "").isdigit() else None
    bank = max((b["size_mib"] for b in hw["kfd_banks"]), default=None)
    hw["carve_out_mib"] = vt
    hw["ttm_limit_mib"] = ttm
    hw["kfd_vram_mib"] = bank
    # apu_prefer_gtt (Linux >= 6.15): KFD reports the TTM pool instead of the carve-out when the carve-out is the smaller one.
    if bank and vt:
        hw["regime"] = "prefer_gtt" if bank > vt * 1.05 else "carveout"
    else:
        hw["regime"] = "unknown"
    return hw


# ------------------------------------------------------------------ studio trees
def trees(W, st, overrides):
    if overrides:
        return overrides
    base = os.path.join(W, "st", "main")
    lf = os.path.join(OUT, "studio_trees.log")
    if not os.path.isdir(os.path.join(base, ".git")):
        os.makedirs(base, exist_ok=True)
        for c in (["git", "init", "-q"], ["git", "fetch", "-q", "--depth", "1", STUDIO_REPO, STUDIO_SHA], ["git", "checkout", "-q", "FETCH_HEAD"]):
            if sh(c, lf, cwd=base, timeout=900):
                st["void"].append("studio fetch failed: %s" % " ".join(c)); return None
    head = subprocess.run(["git", "-C", base, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != STUDIO_SHA:
        st["void"].append("studio head %s != %s" % (head, STUDIO_SHA)); return None
    sums = dict(reversed(ln.split()) for ln in open(os.path.join(HERE, "SHA256SUMS")) if ln.strip())
    out = {"main": base}
    for name, patch in (("orig", "26d-orig.patch"), ("fix", "26d-fix.r159.patch")):
        p = os.path.join(HERE, patch)
        if hashlib.sha256(open(p, "rb").read()).hexdigest() != sums.get(patch):
            st["void"].append("%s sha mismatch" % patch); return None
        d = os.path.join(W, "st", name)
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(base, d, symlinks=True)
        if sh(["git", "-C", d, "apply", "--whitespace=nowarn", p], lf):
            st["void"].append("%s does not apply" % patch); return None
        out[name] = d
    return out


# ------------------------------------------------------------------ plan capture
def capture(py, tree, binp, model, label, env, notorch=False, fake=None):
    cj = os.path.join(OUT, "caps", "cap_%s.json" % label)
    os.makedirs(os.path.dirname(cj), exist_ok=True)
    cmd = [py, os.path.join(HERE, "cap209ci.py"), "--studio", os.path.join(tree, "studio", "backend"), "--bin", binp, "--model", model,
           "--label", label, "--out-json", cj] + sum((["--env", "%s=%s" % kv] for kv in env.items()), [])
    if fake:
        cmd += ["--fake-apu", json.dumps(fake)]
    e = dict(os.environ)
    if notorch:
        e["PYTHONPATH"] = os.path.join(HERE, "notorch") + os.pathsep + e.get("PYTHONPATH", "")
    t = time.time()
    rc = sh(cmd, os.path.join(OUT, "caps", "cap_%s.log" % label), env=e, timeout=900)
    try:
        c = json.load(open(cj, encoding="utf-8"))
    except Exception as ex:  # noqa: BLE001
        c = {"label": label, "ok": "False", "err": "no json rc=%s %r" % (rc, ex)[:200], "argv": []}
    c["cap_s"] = round(time.time() - t, 1)
    log("plan", label, "load_mode=%s" % c.get("load_mode"), "engaged=%d" % len(c.get("engaged_lines") or []),
        "unpriced=%s" % c.get("unpriced"), "ok=%s" % c.get("ok"))
    return c


def tail(argv):
    out, i = [], 1
    while i < len(argv):
        if argv[i] in DROP:
            i += 1 + DROP[argv[i]]; continue
        out.append(argv[i]); i += 1
    return out


def flagdiff(a, b):
    def pairs(x):
        d, i = {}, 0
        while i < len(x):
            if x[i].startswith("-") and i + 1 < len(x) and not x[i + 1].startswith("--"):
                d[x[i]] = x[i + 1]; i += 2
            else:
                d[x[i]] = True; i += 1
        return d
    pa, pb = pairs(a), pairs(b)
    return {k: [pa.get(k), pb.get(k)] for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)}


# ------------------------------------------------------------------ launches
class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True); self.pid = pid; self.stop = False; self.s = {}; self.starved = False

    def run(self):
        while not self.stop:
            mi = meminfo(); g = drm()
            st = {}
            for ln in (_rd("/proc/%d/status" % self.pid) or "").splitlines():
                k, _, v = ln.partition(":")
                if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin"):
                    st[k] = int(v.split()[0]) // 1024
            cur = dict(mem_avail=mi.get("MemAvailable"), cached=mi.get("Cached"), unevict=mi.get("Unevictable"),
                       gtt_used=(g[0].get("mem_info_gtt_used_mib") if g else None), vram_used=(g[0].get("mem_info_vram_used_mib") if g else None),
                       **{k.lower(): v for k, v in st.items()})
            for k, v in cur.items():
                if v is None:
                    continue
                if k == "mem_avail":
                    self.s["min_mem_avail"] = min(v, self.s.get("min_mem_avail", v))
                else:
                    self.s["max_" + k] = max(v, self.s.get("max_" + k, v))
            if cur.get("mem_avail") is not None and cur["mem_avail"] < STARVE_MIB:
                self.starved = True
                try:
                    os.killpg(self.pid, 9)
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(1)


def parse_srv(txt):
    m = re.findall(r"\(load_mode = ([\w+]+)\)", txt)
    bufs = re.findall(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB", txt)
    return {"srv_load_mode": m[-1] if m else None, "n_load_lines": len(m), "model_buffers": {k: float(v) for k, v in bufs},
            "kv_buffers": [float(v) for v in re.findall(r"KV buffer size =\s+([\d.]+) MiB", txt)],
            "fault": len(re.findall(r"Memory access fault|HSA_STATUS_ERROR|out of memory|Segmentation fault|GGML_ASSERT|failed to allocate", txt)),
            "uma_line": "GGML_CUDA_ENABLE_UNIFIED_MEMORY is set" in txt}


def wait_health(port, p, limit=1800):
    t = time.time()
    while time.time() - t < limit:
        if p.poll() is not None:
            return False
        if qbench.health(port, "/health"):
            return True
        time.sleep(2)
    return False


def benv(bindir, cap):
    e = dict(os.environ)
    for k, v in (cap.get("env_added") or {}).items():
        if k != "LD_LIBRARY_PATH":
            e[k] = v
    libs = [bindir] + [p for p in ("/opt/rocm/lib", "/opt/rocm/lib/llvm/lib") if os.path.isdir(p)]
    e["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [os.environ.get("LD_LIBRARY_PATH", "")])
    return e


def launch(st, name, rnd, cap, bindir, model, scens, R):
    rec = {"arm": name, "round": rnd, "plan_load_mode": cap.get("load_mode"), "plan_engaged": len(cap.get("engaged_lines") or []),
           "plan_unpriced": cap.get("unpriced"), "argv": tail(cap.get("argv") or []), "rows": []}
    mi = meminfo(); g = drm()
    rec["pre"] = {"mem_avail": mi.get("MemAvailable"), "gtt_used": g[0].get("mem_info_gtt_used_mib") if g else None}
    for _ in range(30):  # let a previous server's pages go back
        if (rec["pre"]["mem_avail"] or 0) >= MEM_GATE_MIB and (rec["pre"]["gtt_used"] or 0) < GTT_GATE_MIB:
            break
        time.sleep(4); mi = meminfo(); g = drm()
        rec["pre"] = {"mem_avail": mi.get("MemAvailable"), "gtt_used": g[0].get("mem_info_gtt_used_mib") if g else None}
    else:
        rec["status"] = "busy_host"; st["launches"].append(rec); log("launch", name, rnd, "SKIP busy host", rec["pre"]); return rec
    if not rec["argv"]:
        rec["status"] = "no_plan"; st["launches"].append(rec); return rec
    lf = os.path.join(OUT, "srv_%s_r%d.log" % (name, rnd))
    cmd = [os.path.join(bindir, "llama-server"), "-m", model, "--port", str(PORT), "--host", "127.0.0.1"] + rec["argv"]
    env = benv(bindir, cap)
    with open(lf, "w") as f:
        f.write("$ %s\nenv+ %s\n" % (" ".join(cmd), json.dumps({k: v for k, v in (cap.get("env_added") or {}).items() if k != "LD_LIBRARY_PATH"})))
    t = time.time()
    p = subprocess.Popen(cmd, stdout=open(lf, "a"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    smp = Sampler(p.pid); smp.start()
    try:
        if not wait_health(PORT, p):
            rec["status"] = "launch_fail"; rec["rc"] = p.poll()
        else:
            rec["load_s"] = round(time.time() - t, 1)
            for sc in scens:
                try:
                    for r in qbench.scenario(PORT, sc, R, EX):
                        rec["rows"].append({"scen": sc, "turn": r.get("turn"), "md5": hashlib.md5(r["text"].encode()).hexdigest()[:12],
                                            "n": r.get("n"), "dec": r.get("dec"), "pp": r.get("pp"), "srv_dec": r.get("srv_dec"),
                                            "srv_pp": r.get("srv_pp"), "draft_acc": r.get("draft_acc"), "draft_n": r.get("draft_n"),
                                            "head": r.get("head")})
                except Exception as e:  # noqa: BLE001
                    rec["rows"].append({"scen": sc, "err": str(e)[:300]})
            rec["status"] = "ok" if all("md5" in r for r in rec["rows"]) else "scen_err"
            rec["alive_end"] = p.poll() is None
    finally:
        smp.stop = True
        try:
            os.killpg(p.pid, 9)
        except Exception:  # noqa: BLE001
            pass
        try:
            p.wait(30)
        except Exception:  # noqa: BLE001
            pass
        smp.join(5)
    rec["mem"] = smp.s; rec["starved"] = smp.starved
    if smp.starved:
        rec["status"] = "mem_starved"
    rec.update(parse_srv(open(lf, encoding="utf-8", errors="replace").read()))
    st["launches"].append(rec)
    log("launch", name, rnd, rec["status"], "plan=%s srv=%s" % (rec["plan_load_mode"], rec["srv_load_mode"]), "load_s=%s" % rec.get("load_s"),
        "mem=%s" % rec["mem"], [(r.get("scen"), r.get("turn"), r.get("md5"), r.get("dec")) for r in rec["rows"]])
    return rec


def rounds_order(mode, arms):
    if mode == "timing":  # ABBA x3 over M / F
        return [(r, a) for r in range(3) for a in ("M", "F", "F", "M")]
    out = []
    for r in range(2):
        k = r % len(arms)
        out += [(r, a) for a in arms[k:] + arms[:k]]
    return out


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--py", required=True, help="the Studio venv python (ROCm torch + studio.txt)")
    ap.add_argument("--mode", default="shared", choices=("shared", "timing"))
    ap.add_argument("--budget-min", type=float, default=70)
    ap.add_argument("--bin-dir"); ap.add_argument("--model-dir"); ap.add_argument("--trees"); ap.add_argument("--fake-apu")
    a = ap.parse_args()
    W = os.path.abspath(a.work); OUT = os.path.join(W, "out"); os.makedirs(OUT, exist_ok=True)
    fake = json.loads(a.fake_apu) if a.fake_apu else None
    st = {"mode": a.mode, "void": [], "not_run": [], "launches": [], "caps": {}, "budget_min": a.budget_min, "dry": bool(a.bin_dir),
          "fake_apu": bool(fake)}
    sf = os.path.join(OUT, "r209_status.json")

    def save():
        json.dump(st, open(sf, "w", encoding="utf-8"), indent=1)
    st["hw"] = hw_probe(a.py); save()
    log("hw", json.dumps({k: st["hw"].get(k) for k in ("regime", "carve_out_mib", "ttm_limit_mib", "kfd_vram_mib", "torch", "meminfo_mib")}))
    if a.bin_dir:
        bindir = a.bin_dir
    else:
        arc = os.path.join(W, "dl", os.path.basename(SHIP[0]))
        ok, msg = fetch(SHIP[0], arc, SHIP[1])
        if not ok:
            st["void"].append("shipped tarball: %s" % msg); save(); return 3
        d = os.path.join(W, "ship"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        with tarfile.open(arc) as tf:
            tf.extractall(d)
        bindir = os.path.dirname(next(os.path.join(r, "llama-server") for r, _, fs in os.walk(d) if "llama-server" in fs))
    mdir = a.model_dir or os.path.join(W, "m", "q4")
    if not a.model_dir:
        for rel, sha in MFILES:
            ok, msg = fetch(HF % (REPO, REV, rel), os.path.join(mdir, os.path.basename(rel)), sha)
            log("fetch", rel, ok, msg)
            if not ok:
                st["void"].append("model %s: %s" % (rel, msg)); save(); return 3
    model = os.path.join(mdir, os.path.basename(MFILES[0][0]))
    tr = trees(W, st, dict(kv.split("=", 1) for kv in a.trees.split(",")) if a.trees else None)
    if not tr:
        save(); return 3
    binp = os.path.join(bindir, "llama-server")
    # capture-only controls
    for label, tree, env, nt in (("Fo", "fix", {}, False), ("Ms", "main", {SW: "1"}, False), ("M_nt", "main", {}, True),
                                 ("O", "orig", {SW: "1"}, False), ("Fnt", "fix", {SW: "1"}, True)):
        st["caps"][label] = capture(a.py, tr[tree], binp, model, label, env, nt, fake); save()
    m0 = capture(a.py, tr["main"], binp, model, "M_c0", {}, False, fake)
    f0 = capture(a.py, tr["fix"], binp, model, "F_c0", {SW: "1"}, False, fake)
    st["caps"]["M_c0"], st["caps"]["F_c0"] = m0, f0
    st["controls"] = {"Fo_eq_M": tail(st["caps"]["Fo"]["argv"]) == tail(m0["argv"]) and bool(m0["argv"]),
                      "Ms_eq_M": tail(st["caps"]["Ms"]["argv"]) == tail(m0["argv"]) and bool(m0["argv"]),
                      "M_vs_F": flagdiff(tail(m0["argv"]), tail(f0["argv"])),
                      "O_vs_F": flagdiff(tail(st["caps"]["O"]["argv"]), tail(f0["argv"])),
                      "Mnt_vs_M": flagdiff(tail(st["caps"]["M_nt"]["argv"]), tail(m0["argv"])),
                      "env_M_vs_F": [k for k in set(m0.get("env_added") or {}) | set(f0.get("env_added") or {})
                                     if k != "LD_LIBRARY_PATH" and (m0.get("env_added") or {}).get(k) != (f0.get("env_added") or {}).get(k)]}
    save()
    arms = ["M", "F", "M_aa"]
    if st["controls"]["O_vs_F"] and a.mode == "shared":
        arms.append("O")
    tree_of = {"M": ("main", {}), "M_aa": ("main", {}), "F": ("fix", {SW: "1"}), "O": ("orig", {SW: "1"})}
    scens = ("d0", "chat") if a.mode == "shared" else ("d0", "chat", "pp8k")
    per = 6.0 if a.mode == "shared" else 7.0
    for rnd, arm in rounds_order(a.mode, arms):
        if st["budget_min"] - (time.time() - T0) / 60 < per:
            st["not_run"].append("%s r%d: budget" % (arm, rnd)); continue
        t, env = tree_of[arm]
        cap = capture(a.py, tr[t], binp, model, "%s_r%d_%d" % (arm, rnd, len(st["launches"])), env, False, fake)
        R = {"story": qbench.STORY[rnd % len(qbench.STORY)], "chat_seed": 1000 + rnd, "pp8k": qbench.words(5000 + rnd, 8192)}
        launch(st, arm, rnd, cap, bindir, model, scens, R)
        save()
    save()
    log("done", len(st["launches"]), "launches; void", st["void"], "not_run", st["not_run"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
