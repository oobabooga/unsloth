#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run205.py: o1 r205 Muse ngram-mod -> DFlash2 chain runner (Linux ROCm / Linux CUDA / native Windows CUDA). Stdlib only.

  run205.py run  CFG.json OUTDIR          run every launch the config lists (resumes nothing: refuses if OUTDIR/rows.jsonl exists)
  run205.py ballast TARGET_FREE_MIB STATUS_JSON STOP_FILE      (internal: CUDA VRAM ballast child, Linux libcuda / Windows nvcuda)
  run205.py dry CFG.json                 print the expanded launch list and argv (no server started)

CFG (JSON; "@M@" in any argv string = cfg["model_dir"]):
  server, model_dir, env {..}, path_prepend [..] (Windows DLL dirs / Linux LD_LIBRARY_PATH), vram "nvidia" | "amdgpu",
  port, rounds, round_order {"even": [...], "odd": [...]}, r_rounds [0] (rounds that run the spec-off reference R),
  arms {NAME: {"argv": [...], "cells": [...]}}, eng {"arm": "ENG", "argv": [...], "cells": ["d0", "d16k"]} (verbosity-5 launch),
  fit {"ballast_free_mib": 23500 | null, "launches": [{"arm": "C24wx", "argv": [...], "cells": ["fill4"]}, ...]},
  opts {edit_n, edit_max, long_n, long_max, fill_frac, fill_gen, ready_s}
Cells: d0 (fresh 256-token story), chat (3 turns x 128), d16k (16K repeated fill + story ask; the row 195B cell), edit (corpus150
code edits, reasoning_effort low), long (top-2 logprobs, the token-level text gate), mix4 (1 copy + 3 fresh concurrent),
fill4 (WORST CASE for the chain's 64-row price: 4 concurrent slots, each prompt = fill_frac x n_ctx / 4 tokens of repeated
text sized with the server's own /tokenize, then "repeat the last passage word for word": all 4 slots verify 64-token
ngram-mod drafts in the same ubatch near a full unified KV).
Rows -> OUTDIR/rows.jsonl (one per request, plus one 'engage' row per launch with impl stats, reserve sizes, VRAM min free /
max used, OOM flag, cgroup CPU throttling delta). Server logs OUTDIR/srv_<arm>_r<round>.log.
FEEDBACK 12-21: sha covers reasoning_content + content; impl names are matched by prefix ("draft-dflash" matches the
"draft-dflash2" the r14.2 binary prints)."""
import ctypes, hashlib, json, os, re, signal, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
J = os.path.join
WIN = os.name == "nt"
MiB = 1 << 20
NDEC = 256
LOW = {"chat_template_kwargs": {"reasoning_effort": "low"}}
LONG_Q = ["Explain, step by step, how a hash map handles collisions, then compare open addressing with separate chaining. "
          "Use a short Python example for each.",
          "Write a detailed guide for planning a three-day hiking trip in the mountains: gear, food, safety, daily route plan."]
DEF_OPTS = {"edit_n": 6, "edit_max": 1536, "long_n": 2, "long_max": 768, "fill_frac": 0.93, "fill_gen": 320, "ready_s": 1200}
PORT = 18605


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def sub(x, md):
    return [s.replace("@M@", md) if isinstance(s, str) else s for s in x]


def http(path, body=None, timeout=3600):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def chat(messages, max_tokens, extra=None, logprobs=False):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_p": 1, "top_k": 1, "seed": 1, "stream": True,
            "stream_options": {"include_usage": True}}
    if logprobs:
        body.update(logprobs=True, top_logprobs=5)
    body.update(extra or {})
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; cont = []; reas = []; toks = []; usage = timings = None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            d = ln[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except Exception:
                continue
            usage = j.get("usage") or usage
            timings = j.get("timings") or timings
            for c in j.get("choices") or []:
                de = c.get("delta") or {}
                sc, sr = de.get("content") or "", de.get("reasoning_content") or ""
                if sc or sr:
                    now = time.time(); t_first = t_first or now; t_last = now
                    cont.append(sc); reas.append(sr)
                for lp in ((c.get("logprobs") or {}).get("content") or []):
                    toks.append([lp.get("token"), [[t.get("token"), t.get("logprob")] for t in (lp.get("top_logprobs") or [])]])
    t_end = time.time(); c_txt, r_txt = "".join(cont), "".join(reas)
    n = (usage or {}).get("completion_tokens") or len(cont)
    dec = (n - 1) / (t_last - t_first) if (t_first and t_last and t_last > t_first and n > 1) else None
    h = lambda s: hashlib.sha1(s.encode()).hexdigest()[:12]
    row = {"n": n, "n_prompt": (usage or {}).get("prompt_tokens"), "ttft": round((t_first or t_end) - t0, 4),
           "dec": round(dec, 2) if dec else None, "wall": round(t_end - t0, 3), "t0": round(t0, 3),
           "t_first": round(t_first, 3) if t_first else None, "t_last": round(t_last, 3) if t_last else None,
           "sha": h(r_txt + "\x00" + c_txt), "sha_c": h(c_txt), "sha_r": h(r_txt), "len_c": len(c_txt), "len_r": len(r_txt)}
    if timings:
        row.update(srv_pp=timings.get("prompt_per_second"), srv_dec=timings.get("predicted_per_second"),
                   draft_n=timings.get("draft_n"), draft_acc=timings.get("draft_n_accepted"))
    if logprobs:
        row["toks"] = toks
    return row, c_txt


def story_ask(R):
    return "Write an original story of about 600 words about %s. Do not quote or summarise any text above." % R["story"]


def fill_prompt(P, k, n_tokens):
    """Repeated-text prompt of exactly about n_tokens server tokens (distinct rotation per slot k, so no two slots share a prefix)."""
    Rs = P["rounds"]; parts = []; i = 0
    unit = len(http("/tokenize", {"content": Rs[k % len(Rs)]["d16k"]})["tokens"])
    while len(parts) * unit < n_tokens + unit:
        parts.append(Rs[(k + i) % len(Rs)]["d16k"]); i += 1
    toks = http("/tokenize", {"content": "\n\n".join(parts)})["tokens"][:max(1, n_tokens)]
    return http("/detokenize", {"tokens": toks})["content"], len(toks)


def cells(P, C, rnd, want, opts, n_ctx):
    Rs = P["rounds"]; R = Rs[rnd % len(Rs)]; ask = story_ask(R); out = []
    if "warm" in want:   # the first long prompt after a start is 4 to 6% off: thrown away
        q = Rs[(rnd + 1) % len(Rs)]; out.append(("warm", chat([{"role": "user", "content": q["d16k"][:30000] + "\n\nSummarise."}], 32)[0]))
    if "d0" in want:
        out.append(("d0", chat([{"role": "user", "content": ask}], NDEC)[0]))
    if "chat" in want:
        import random
        rr = random.Random(11 + rnd); msgs = []
        topics = ["sorting algorithms", "the history of tea", "how vaccines work", "bridge engineering", "volcanoes", "jazz"]
        for t in range(3):
            msgs.append({"role": "user", "content": "Tell me something interesting about %s in a few paragraphs." % rr.choice(topics)})
            row, txt = chat(msgs, 128); row["turn"] = t; out.append(("chat", row))
            msgs.append({"role": "assistant", "content": txt})
    if "d16k" in want:
        out.append(("d16k", chat([{"role": "user", "content": R["d16k"] + "\n\n" + ask}], NDEC)[0]))
    if "edit" in want:
        for t in [t for t in C if t["kind"] == "edit"][:opts["edit_n"]]:
            row, _ = chat(t["messages"], min(opts["edit_max"], t["max_tokens"]), LOW); row["tag"] = t["tag"]; out.append(("edit", row))
    if "long" in want:
        for i, q in enumerate(LONG_Q[:opts["long_n"]]):
            row, _ = chat([{"role": "user", "content": q}], opts["long_max"], None, logprobs=True); row["tag"] = "long%d" % i
            out.append(("long", row))
    if "textlp" in want:   # untimed text cells with top-2 logprobs, to classify every greedy difference
        import random
        for k in range(opts.get("lp_n", 3)):
            Q = Rs[k % len(Rs)]
            for tag, m in (("d0_%d" % k, story_ask(Q)), ("d16k_%d" % k, Q["d16k"] + "\n\n" + story_ask(Q))):
                row, _ = chat([{"role": "user", "content": m}], NDEC, None, logprobs=True); row["tag"] = tag; out.append(("textlp", row))
            rr = random.Random(11 + k); msgs = []   # the timed chat cell of round k, own history
            topics = ["sorting algorithms", "the history of tea", "how vaccines work", "bridge engineering", "volcanoes", "jazz"]
            for t in range(3):
                msgs.append({"role": "user", "content": "Tell me something interesting about %s in a few paragraphs." % rr.choice(topics)})
                row, txt = chat(msgs, 128, None, logprobs=True); row["tag"] = "chat_%d_t%d" % (k, t); out.append(("textlp", row))
                msgs.append({"role": "assistant", "content": txt})
        for t in [t for t in C if t["kind"] == "edit"][:opts["edit_n"]]:
            row, _ = chat(t["messages"], min(opts["edit_max"], t["max_tokens"]), LOW, logprobs=True); row["tag"] = t["tag"]; out.append(("textlp", row))
    if "mix4" in want or "fill4" in want:
        for rep in range(opts.get("mix_reps", 1) if "mix4" in want else 0):   # rep 0 = row 292's cell exactly; later reps use other texts
            Q = Rs[(rnd + rep) % len(Rs)]
            jobs = [("mix4_copy", [{"role": "user", "content": Q["d16k"][:24000] + "\n\n" + story_ask(Q)}], 192)] + \
                   [("mix4_fresh", [{"role": "user", "content": story_ask(Rs[(rnd + rep + k) % len(Rs)]) + " Variant %d." % (10 * rep + k)}], 192)
                    for k in (1, 2, 3)]
            out += [(nm, dict(r, rep=rep)) for nm, r in run_concurrent(jobs, "mix4_all")]
        if "fill4" in want:
            per = int(opts["fill_frac"] * n_ctx / 4) - opts["fill_gen"] - 256
            jobs = []
            for k in range(4):
                txt, nt = fill_prompt(P, rnd + k, per)
                jobs.append(("fill4_slot", [{"role": "user", "content": txt + "\n\nNow repeat the last passage above word for word, "
                                             "from its first sentence, without any comment."}], opts["fill_gen"]))
            out += run_concurrent(jobs, "fill4_all", {"fill_per_slot_target": per, "n_ctx": n_ctx})
    return out


def run_concurrent(jobs, agg_name, agg_extra=None):
    res = [None] * len(jobs)

    def w(i, m, mt):
        try:
            res[i] = chat(m, mt)[0]
        except Exception as e:
            res[i] = {"err": repr(e)[:300]}
    th = [threading.Thread(target=w, args=(i, m, mt)) for i, (_, m, mt) in enumerate(jobs)]
    t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
    out = []
    for i, ((nm, _, _), r) in enumerate(zip(jobs, res)):
        r = dict(r or {}); r["slot_job"] = i; out.append((nm, r))
    ok = [r for r in res if r and "err" not in r]
    ntot = sum(r.get("n") or 0 for r in ok)
    agg = {"n": ntot, "wall": round(wall, 3), "dec": round(ntot / wall, 2) if wall > 0 else None, "n_err": len(res) - len(ok),
           "sum_prompt": sum(r.get("n_prompt") or 0 for r in ok)}
    tf = [r["t_first"] for r in ok if r.get("t_first")]; tl = [r["t_last"] for r in ok if r.get("t_last")]
    if len(tf) == len(jobs) and len(tl) == len(jobs):   # time all decode windows overlap (every slot decoding at once)
        agg["overlap_s"] = round(max(0.0, min(tl) - max(tf)), 3); agg["span_s"] = round(max(tl) - min(tf), 3)
    agg.update(agg_extra or {})
    out.append((agg_name, agg))
    return out


# ------------------------------------------------------------------ VRAM / CPU sampling
def amdgpu_dev():
    best = None
    for d in sorted(os.listdir("/sys/class/drm")) if os.path.isdir("/sys/class/drm") else []:
        p = "/sys/class/drm/%s/device" % d
        try:
            tot = int(open(p + "/mem_info_vram_total").read())
        except Exception:
            continue
        if re.fullmatch(r"card\d+", d) and (best is None or tot > best[1]):
            best = (p, tot)
    return best[0] if best else None


class Vram(threading.Thread):
    def __init__(self, kind):
        super().__init__(daemon=True); self.kind = kind; self.stop_ = False; self.min_free = None; self.max_used = None
        self.dev = amdgpu_dev() if kind == "amdgpu" else None

    def sample(self):
        if self.kind == "nvidia":
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0].split(",")
            return int(o[0]), int(o[1])
        if self.dev:
            tot = int(open(self.dev + "/mem_info_vram_total").read()) >> 20; used = int(open(self.dev + "/mem_info_vram_used").read()) >> 20
            return tot - used, used
        raise RuntimeError("no VRAM source")

    def run(self):
        while not self.stop_:
            try:
                f, u = self.sample()
                self.min_free = f if self.min_free is None else min(self.min_free, f)
                self.max_used = u if self.max_used is None else max(self.max_used, u)
            except Exception:
                pass
            time.sleep(0.5 if self.kind == "amdgpu" else 1.0)


def cpu_stat():
    try:
        return {ln.split()[0]: int(ln.split()[1]) for ln in open("/sys/fs/cgroup/cpu.stat")}
    except Exception:
        return {}


# ------------------------------------------------------------------ server lifecycle
def wait_ready(proc, ready_s):
    t0 = time.time()
    while time.time() - t0 < ready_s:
        if proc.poll() is not None:
            return "exited rc=%s" % proc.returncode
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=5) as r:
                if r.status == 200:
                    return None
        except Exception:
            pass
        time.sleep(2)
    return "not ready in %d s" % ready_s


def stop(proc):
    try:
        if WIN:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, signal.SIGINT)
        proc.wait(30)
    except Exception:
        try:
            proc.kill() if WIN else os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(30)
        except Exception:
            pass


OOM_KEYS = ("out of memory", "failed to allocate", "cudaErrorMemoryAllocation", "CUDA error", "hipErrorOutOfMemory", "ROCm error",
            "HIP error", "ErrorOutOfDeviceMemory", "Killed")


def grep_log(lg):
    s = open(lg, errors="replace").read() if os.path.exists(lg) else ""
    stats = {}
    for ln in s.splitlines():
        if "statistics" in ln and "#gen drafts" in ln:
            try:
                typ = ln.split("statistics", 1)[1].split(":", 1)[0].strip()
                g = int(ln.split("#gen drafts =", 1)[1].split(",", 1)[0]); gt = int(ln.split("#gen tokens =", 1)[1].split(",", 1)[0])
                at = int(ln.split("#acc tokens =", 1)[1].split(",", 1)[0].split()[0])
                cur = stats.setdefault(typ, {"gen_drafts": 0, "gen_tokens": 0, "acc_tokens": 0, "lines": 0})
                # per-slot lines are cumulative per slot: keep the max per slot line count as a lower bound and the sum as
                # an upper bound; engagement only needs > 0
                cur["gen_drafts"] = max(cur["gen_drafts"], g); cur["gen_tokens"] = max(cur["gen_tokens"], gt)
                cur["acc_tokens"] = max(cur["acc_tokens"], at); cur["lines"] += 1
            except Exception:
                pass
    impls = sorted(set(re.findall(r"adding speculative implementation '([^']+)'", s)))
    reserves = [float(x) for x in re.findall(r"sched_reserve:\s+(?:CUDA0|ROCm0|Vulkan0)\s+compute buffer size =\s+([0-9.]+) MiB", s)]
    outmax = [int(x) for x in re.findall(r"n_outputs_max\s+=\s+(\d+)", s)]
    kv = [float(x) for x in re.findall(r"(?:CUDA0|ROCm0|Vulkan0) KV buffer size =\s+([0-9.]+) MiB", s)]
    return {"impl_stats": stats, "impls": impls, "reserves_mib": reserves, "n_outputs_max": outmax, "kv_mib": kv,
            "oom": any(k in s for k in OOM_KEYS)}


def proc_cpu(pid):
    try:
        f = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split(); return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    except Exception:
        return 0.0


def launch(cfg, name, argv, cell_list, rnd, od, rf, P, C, extra_row=None):
    cmd = [cfg["server"]] + sub(argv, cfg["model_dir"]) + ["--host", "127.0.0.1", "--port", str(PORT)]
    env = dict(os.environ); env.update(cfg.get("env") or {})
    pp = cfg.get("path_prepend") or []
    if pp:
        key = "PATH" if WIN else "LD_LIBRARY_PATH"
        env[key] = os.pathsep.join(pp + [env.get(key, "")])
    n_ctx = int(argv[argv.index("-c") + 1]) if "-c" in argv else 0
    lg = J(od, "srv_%s_r%d.log" % (name, rnd))
    with open(lg, "w") as lf:
        lf.write("# cmd: %s\n" % " ".join(cmd))
    vr = Vram(cfg.get("vram", "nvidia")); vr.start(); t0 = time.time(); cs0 = cpu_stat()
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    proc = subprocess.Popen(cmd, stdout=open(lg, "a"), stderr=subprocess.STDOUT, env=env, **kw)
    err = wait_ready(proc, cfg["opts"]["ready_s"])
    la = os.getloadavg() if hasattr(os, "getloadavg") else (0, 0, 0)
    base = dict({"load1": round(la[0], 2), "arm": name, "round": rnd, "load_s": round(time.time() - t0, 1), "n_ctx": n_ctx}, **(extra_row or {}))
    if err:
        stop(proc); vr.stop_ = True
        rf.write(json.dumps(dict(base, status="no_server", err=err, log=grep_log(lg))) + "\n"); rf.flush()
        return False
    died = False; emu = None
    if extra_row and extra_row.get("quota"):   # cgroup cpu.max stand-in for the server process (row 205c's calibrated emulator)
        sys.path.insert(0, HERE); import quota205
        emu = quota205.CFSEmu(proc.pid); emu.q = extra_row["quota"]; emu.start()
    c0 = proc_cpu(proc.pid); tc0 = time.time()
    try:
        for scen, row in cells(P, C, rnd, cell_list, cfg["opts"], n_ctx):
            st = "ok" if "err" not in (row or {}) else "req_error"
            rf.write(json.dumps(dict(base, scen=scen, status=st, **(row or {}))) + "\n"); rf.flush()
    except Exception as e:
        rf.write(json.dumps(dict(base, status="req_error", err=repr(e)[:300])) + "\n")
    base["srv_cores"] = round((proc_cpu(proc.pid) - c0) / max(1e-9, time.time() - tc0), 3)
    if emu:
        base["emu_stopped_s"] = round(emu.stopped_s, 2); emu.stop_ = True; emu.join(2)
    died = proc.poll() is not None
    stop(proc); vr.stop_ = True; time.sleep(1.2)
    cs1 = cpu_stat()
    thr = {k: cs1.get(k, 0) - cs0.get(k, 0) for k in ("usage_usec", "nr_throttled", "throttled_usec") if k in cs1}
    rf.write(json.dumps(dict(base, status="engage", min_free_mib=vr.min_free, max_used_mib=vr.max_used, server_died=died,
                             cgroup_cpu=thr, wall_s=round(time.time() - t0, 1), **grep_log(lg))) + "\n")
    rf.flush()
    return True


# ------------------------------------------------------------------ ballast child (run203c / k237 logic; Windows touches chunks so WDDM keeps them resident)
def ballast_hip(target, status, stopf):
    h = ctypes.CDLL(os.environ.get("HIP_LIB", "libamdhip64.so")); assert h.hipInit(0) == 0
    n, want, names = ctypes.c_int(), os.environ.get("DEV_MATCH", "").lower(), []; assert h.hipGetDeviceCount(ctypes.byref(n)) == 0
    for i in range(n.value):   # an integrated GPU can sit beside the card: hold memory on the card under test only
        b = ctypes.create_string_buffer(256); h.hipDeviceGetName(b, 256, i); names.append(b.value.decode(errors="replace"))
    dev = [i for i, x in enumerate(names) if want in x.lower()]
    if len(dev) != 1 or h.hipSetDevice(dev[0]) != 0:
        raise SystemExit("ballast: need exactly one %r in %s" % (want, names))
    f, t = ctypes.c_size_t(), ctypes.c_size_t(); chunks = []

    def free():
        assert h.hipMemGetInfo(ctypes.byref(f), ctypes.byref(t)) == 0; return f.value >> 20
    for step in (1024, 256, 64, 16):
        while free() - step >= target:
            p = ctypes.c_void_p()
            if h.hipMalloc(ctypes.byref(p), ctypes.c_size_t(step * MiB)) != 0:
                break
            assert h.hipMemset(p, 0, ctypes.c_size_t(step * MiB)) == 0; chunks.append((p.value, step))
    h.hipDeviceSynchronize()
    json.dump({"held_mib": sum(s for _, s in chunks), "free_mib": free(), "total_mib": t.value >> 20, "device": names[dev[0]]}, open(status, "w"))
    while not os.path.exists(stopf):
        time.sleep(1.0)


def ballast(target, status, stopf):
    cu = ctypes.WinDLL("nvcuda.dll") if WIN else ctypes.CDLL("libcuda.so.1")

    def ck(r, what):
        if r != 0:
            raise SystemExit("%s failed: CUresult %d" % (what, r))
    ck(cu.cuInit(0), "cuInit")
    dev = ctypes.c_int(); ck(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p(); ck(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
    free, total = ctypes.c_size_t(), ctypes.c_size_t()

    def info():
        ck(cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)), "cuMemGetInfo")
        return free.value >> 20, total.value >> 20
    chunks = []
    for step in (1024, 256, 64, 16):
        while True:
            f, _ = info()
            if f - step < target:
                break
            p = ctypes.c_uint64()
            if cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(step * MiB)) != 0:
                break
            ck(cu.cuMemsetD8_v2(p, ctypes.c_ubyte(0), ctypes.c_size_t(step * MiB)), "cuMemsetD8")
            chunks.append((p.value, step))
    ck(cu.cuCtxSynchronize(), "cuCtxSynchronize")
    f, t = info()
    json.dump({"held_mib": sum(s for _, s in chunks), "free_mib": f, "total_mib": t}, open(status, "w"))
    i = 0
    while not os.path.exists(stopf):
        i += 1
        for p, s in chunks:
            cu.cuMemsetD8_v2(ctypes.c_uint64(p), ctypes.c_ubyte(i & 0xff), ctypes.c_size_t(MiB))
        cu.cuCtxSynchronize(); time.sleep(1.0)


def expand(cfg):
    """[(name, argv, cells, round)] in run order, main rounds then ENG; the fit leg is separate."""
    L = []
    for r in range(cfg["rounds"]):
        seq = ([] if r not in cfg.get("r_rounds", [0]) else ["R"]) + cfg["round_order"]["even" if r % 2 == 0 else "odd"]
        for nm in seq:
            a = cfg["arms"][nm]; L.append((nm, a["argv"], a["cells"], r))
    if cfg.get("eng"):
        L.append((cfg["eng"]["arm"], cfg["eng"]["argv"], cfg["eng"]["cells"], 0))
    return L + [(x["arm"], x["argv"], x["cells"], x["round"], x.get("extra")) for x in cfg.get("post", [])]


def run(cfgp, od):
    cfg = json.load(open(cfgp)); cfg["opts"] = dict(DEF_OPTS, **(cfg.get("opts") or {}))
    global PORT
    PORT = cfg.get("port", PORT)
    os.makedirs(od, exist_ok=True)
    if os.path.exists(J(od, "rows.jsonl")):
        sys.exit("refusing: %s exists (move it aside)" % J(od, "rows.jsonl"))
    P = json.load(open(J(HERE, "prompts.json"))); C = json.load(open(J(HERE, "corpus150.json")))["tasks"]
    rf = open(J(od, "rows.jsonl"), "a")
    json.dump(cfg, open(J(od, "cfg_used.json"), "w"), indent=1)
    for nm, argv, cl, r, *ex in expand(cfg):
        if os.path.exists(J(od, "STOPNOW")):
            log("STOPNOW"); rf.close(); return
        log("round", r, "arm", nm); launch(cfg, nm, argv, cl, r, od, rf, P, C, ex[0] if ex else None)
    fit = cfg.get("fit") or {}
    if fit.get("launches"):
        groups = {}
        for L in fit["launches"]:
            groups.setdefault(L.get("ballast_free_mib", fit.get("ballast_free_mib")), []).append(L)
        for target, Ls in groups.items():
            bp = None; binfo = {"target": None}
            if target:
                st, sp = J(od, "ballast_%s.json" % target), J(od, "ballast_%s.stop" % target)
                for f in (st, sp):
                    if os.path.exists(f):
                        os.remove(f)
                kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
                bp = subprocess.Popen([sys.executable, "-I", "-u", os.path.abspath(__file__), "ballast", str(target), st, sp],
                                      stdout=open(J(od, "ballast.log"), "a"), stderr=subprocess.STDOUT, **kw)
                for _ in range(240):
                    if os.path.exists(st) or bp.poll() is not None:
                        break
                    time.sleep(1)
                binfo = json.load(open(st)) if os.path.exists(st) else {"err": "ballast did not start"}
                binfo["target"] = target
            rf.write(json.dumps({"status": "ballast", "info": binfo}) + "\n"); rf.flush()
            if "err" not in binfo:
                time.sleep(3)
                for L in Ls:
                    log("fit arm", L["arm"], "ballast", target)
                    launch(cfg, L["arm"], L["argv"], L["cells"], L.get("round", 0), od, rf, P, C, {"ballast_free_mib": binfo.get("free_mib"), "leg": L.get("leg")})
                    if os.path.exists(J(od, "STOPNOW")):
                        break
            if bp:
                open(sp, "w").close()
                try:
                    bp.wait(60)
                except Exception:
                    bp.kill()
    rf.close(); log("=== RUN205 DONE ===")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "ballast":
        (ballast_hip if os.environ.get("HIP_LIB") else ballast)(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "dry":
        cfg = json.load(open(sys.argv[2]))
        for nm, argv, cl, r, *ex in expand(cfg):
            print("r%d %-6s %s | %s" % (r, nm, ",".join(cl), " ".join(sub(argv, cfg["model_dir"]))))
        for L in (cfg.get("fit") or {}).get("launches", []):
            print("fit %-6s ballast=%s %s | %s" % (L["arm"], L.get("ballast_free_mib", cfg["fit"].get("ballast_free_mib")),
                                                   ",".join(L["cells"]), " ".join(sub(L["argv"], cfg["model_dir"]))))
    else:
        sys.exit(__doc__)
