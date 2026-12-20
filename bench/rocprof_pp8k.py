#!/usr/bin/env python3
"""rocprof_pp8k.py: one rocprofv3 kernel trace of Studio Auto's real HIP launch of Qwen4-35B-A3B UD-Q4_K_XL doing one pp8k
on an AMD CI gfx1151 Linux runner (o1 round 169, prefill-gap attribution).

Setup is i24596.py's (imported, not copied): r14.2 b13171-mix-036ab38 ROCm gfx1151 prebuilt (sha256 = GitHub digest), the
model at a pinned revision (sha256 = LFS, model_sha.json), unsloth main cloned, Studio's Auto argv + env captured plan-only
on THIS host by studio_argv_real.py (ROCm torch importable, --spec auto, --ctx 0), cleaned exactly like the U_hip arm.

Runs (same argv, same env, same deterministic request sequence, fresh server each):
  untraced r0..rN-1  warmup ("Say hello in five words.", 16 tok), 5 s pause, measured pp8k (fixed prompt, 2 tok out)
  traced             rocprofv3 --kernel-trace --memory-copy-trace --stats --output-format csv -d D -o pp8k -- llama-server ...
                     same warmup + pause + measured pp8k, 3 s pause, SIGINT to the process group (rocprofv3 flushes at exit)
The measured request is bracketed by clock markers in CLOCK_BOOTTIME / CLOCK_MONOTONIC / CLOCK_REALTIME ns (out/run.json);
summ_rocprof.py picks the clock domain the trace uses (the one whose window holds the kernels) or falls back to the
largest busy cluster after warmup.

Outcome (out/status.json "outcome", exit code): OK 0 | NOT_RUN 3 (no rocprofv3 / no setup) | FAILED 4 (traced run failed)
| VOID 5 (summ_rocprof judged the trace void). Never a pass without a trace.
"""
import argparse, glob, hashlib, json, os, re, shutil, signal, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import i24596 as K  # noqa: E402  (fetch / unpack / probe / capture_python / clean / ASSETS / FILES / Q4 / REV)

PORT = 18441
EX = {"chat_template_kwargs": {"enable_thinking": False}}
FLAGS_FULL = ["--kernel-trace", "--memory-copy-trace", "--stats", "--output-format", "csv"]
FLAGS_MIN = ["--kernel-trace", "--stats", "--output-format", "csv"]
ENGAGE_RE = re.compile(r"ROCm0|HIP0|using device|model buffer size|n_ctx|n_ubatch|n_batch|kv_unified|n_slots|MTP|draft|speculative|"
                       r"spec |flash|Flash|resolve_fused_ops|offload|system_info|build|ggml_cuda_init|compute buffer|"
                       r"\bW |warn|WARN|error|ERROR|fault|abort", re.I)
log = K.log


def clocks():
    return {"boottime": time.clock_gettime_ns(time.CLOCK_BOOTTIME), "monotonic": time.clock_gettime_ns(time.CLOCK_MONOTONIC),
            "realtime": time.time_ns()}


def health(port):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def chat(port, content, max_tokens, extra=None):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0, "top_p": 1, "seed": 1,
            "stream": False, "cache_prompt": False}
    body.update(EX)
    body.update(extra or {})
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    c0 = clocks(); t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        j = json.loads(r.read().decode("utf-8", "replace"))
    wall = time.perf_counter() - t0; c1 = clocks()
    tm = j.get("timings") or {}
    return {"wall_s": round(wall, 4), "t_start": c0, "t_end": c1, "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
            "prompt_per_second": tm.get("prompt_per_second"), "predicted_n": tm.get("predicted_n"),
            "predicted_ms": tm.get("predicted_ms"), "usage": j.get("usage"),
            "predicted_per_second": tm.get("predicted_per_second"), "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
            "text_md5": hashlib.md5(_content(j).encode("utf-8")).hexdigest(), "text": _content(j)[:2000],
            "finish_reason": ((j.get("choices") or [{}])[0]).get("finish_reason"),
            "logprobs_md5": _lp_md5(j)}


def _lp_md5(j):
    lp = ((j.get("choices") or [{}])[0]).get("logprobs")
    return hashlib.md5(json.dumps(lp, sort_keys=True).encode("utf-8")).hexdigest() if lp else None


def _content(j):
    m = ((j.get("choices") or [{}])[0].get("message") or {})
    return (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")


def stop(p, sig_wait=900):
    """SIGINT to the group (llama-server exits its loop, rocprofv3's fini writes the CSVs), then SIGTERM / SIGKILL."""
    if p.poll() is not None:
        return {"rc": p.returncode, "how": "already exited"}
    t0 = time.time()
    for sig, w in ((signal.SIGINT, sig_wait), (signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            break
        try:
            p.wait(timeout=w)
            return {"rc": p.returncode, "how": signal.Signals(sig).name, "stop_s": round(time.time() - t0, 1)}
        except subprocess.TimeoutExpired:
            continue
    return {"rc": p.poll(), "how": "unkillable?", "stop_s": round(time.time() - t0, 1)}


def one_run(tag, cmd, env, prompt, O, ready_s, pp_tokens=2, decode=None, pp_extra=None):
    lf_path = os.path.join(O, "srv_%s.log" % tag)
    res = {"tag": tag, "cmd": cmd, "log": os.path.basename(lf_path)}
    tw = time.time()
    while health(PORT) and time.time() - tw < 120:
        time.sleep(3)
    with open(lf_path, "w", encoding="utf-8", errors="replace") as lf:
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        ok = False
        while time.time() - t0 < ready_s:
            if p.poll() is not None:
                break
            if health(PORT):
                ok = True; break
            time.sleep(1)
        res["load_s"] = round(time.time() - t0, 1)
        if not ok:
            res["status"] = "no_server"; res["stop"] = stop(p, 300)
        else:
            try:
                res["warmup"] = chat(PORT, "Say hello in five words.", 16)
                time.sleep(5)
                res["pp8k"] = chat(PORT, prompt, pp_tokens, pp_extra)
                if decode:  # (prompt, max_tokens): short-prompt decode (d0) after the measured prefill
                    time.sleep(2)
                    res["d0"] = chat(PORT, decode[0], decode[1])
                res["status"] = "ok"
                time.sleep(3)
            except Exception as e:  # noqa: BLE001
                res["status"] = "req_error"; res["err"] = "%s: %s" % (type(e).__name__, str(e)[:500])
            res["alive_before_stop"] = p.poll() is None
            res["stop"] = stop(p)
    txt = open(lf_path, encoding="utf-8", errors="replace").read()
    res["engagement"] = [ln.rstrip()[:400] for ln in txt.splitlines() if ENGAGE_RE.search(ln)][:200]
    log(tag, res.get("status"), "load", res.get("load_s"), "pp8k", {k: (res.get("pp8k") or {}).get(k) for k in ("prompt_n", "prompt_ms", "prompt_per_second")},
        "stop", res.get("stop"))
    return res


def find_rocprof():
    for c in (shutil.which("rocprofv3"), "/opt/rocm/bin/rocprofv3", *sorted(glob.glob("/opt/rocm*/bin/rocprofv3"))):
        if c and os.path.exists(c) and os.access(c, os.X_OK):
            return c
    return None


def accepted_flags(rp, O):
    """rocprofv3 --help: pick the full flag set when every flag is listed, else the minimal one; record why."""
    try:
        r = subprocess.run([rp, "--help"], capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
        h = r.stdout + r.stderr
    except Exception as e:  # noqa: BLE001
        h = "help failed: %s" % e
    open(os.path.join(O, "rocprofv3_help.txt"), "w", encoding="utf-8").write(h)
    try:
        v = subprocess.run([rp, "--version"], capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
        open(os.path.join(O, "rocprofv3_version.txt"), "w", encoding="utf-8").write(v.stdout + v.stderr)
    except Exception:  # noqa: BLE001
        pass
    have = lambda f: re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(f), h) is not None  # noqa: E731
    sets = []
    if all(have(f) for f in ("--kernel-trace", "--memory-copy-trace", "--stats", "--output-format")):
        sets.append(("full", FLAGS_FULL))
    sets.append(("min", FLAGS_MIN))
    sets.append(("bare", ["--kernel-trace", "--stats"]))  # last resort (rocpd default on 7.x: summ converts / reports)
    return sets, {f: have(f) for f in FLAGS_FULL if f.startswith("--")}


def parse_env(items):
    """--env K=V (repeatable) -> dict; K= (empty value) means: unset K for the server."""
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k:
            raise SystemExit("--env wants K=V, got %r" % it)
        out[k] = v
    return out


def apply_env(env, extra):
    e = dict(env)
    for k, v in (extra or {}).items():
        if v == "":
            e.pop(k, None)
        else:
            e[k] = v
    return e


def setup(W, O, st, save, bins_fn=None, lib_dirs=()):
    """Downloads (model, prebuilt unless bins_fn), the capture venv, Studio's Auto argv captured against the llama-server in use.
    bins_fn: callable run in parallel with the downloads that returns the llama-server directory to use instead of the r14.2
    prebuilt (a local build). lib_dirs: extra LD_LIBRARY_PATH entries put right after the bins dir (the build's ROCm lib).
    Returns (cmd, env, prompt) or exits 3 (NOT_RUN)."""
    sh = json.load(open(os.path.join(HERE, "model_sha.json"), encoding="utf-8"))
    md = os.path.join(W, "m", "q4q4")
    import concurrent.futures as cf
    t0 = time.time()
    u, s = K.ASSETS["hip"]
    with cf.ThreadPoolExecutor(6) as ex:
        futs = [] if bins_fn else [ex.submit(K.fetch, u, os.path.join(W, "dl", os.path.basename(u)), s)]
        futs += [ex.submit(K.fetch, "https://huggingface.co/%s/resolve/%s/%s" % (K.Q4, K.REV, f), os.path.join(md, os.path.basename(f)),
                           sh["%s@%s/%s" % (K.Q4, K.REV, f)][0]) for f in K.FILES]
        cap = ex.submit(K.capture_python, W, O)
        bfut = ex.submit(bins_fn) if bins_fn else None
        bad = False
        for f in futs:
            try:
                log(f.result())
            except Exception as e:  # noqa: BLE001
                bad = True; st["notes"].append("fetch failed: %s" % e); log("FETCH FAILED", e)
        cap_py, cap_gpu = cap.result()
        hb = None
        if bfut:
            try:
                hb = bfut.result()
            except Exception as e:  # noqa: BLE001
                st["notes"].append("NOT RUN: bins_fn failed: %s" % e); save(); log(st["notes"][-1]); sys.exit(3)
    st["setup_s"] = round(time.time() - t0); st["torch_gpu"] = cap_gpu
    if bad:
        st["notes"].append("NOT RUN: downloads failed"); save(); sys.exit(3)
    if hb is None:
        hb = K.unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", "hip"))
    if callable(lib_dirs):
        lib_dirs = lib_dirs()
    st["bins"] = hb; st["lib_dirs"] = list(lib_dirs)
    ldp = os.pathsep.join([hb, *lib_dirs, os.environ.get("LD_LIBRARY_PATH", "")])
    os.environ["LD_LIBRARY_PATH"] = ldp  # K.probe / K.env_for read os.environ
    pv = K.probe("hip", hb, O)
    if not any(t in pv for t in ("ROCm0", "HIP0")):
        st["notes"].append("NOT RUN: HIP bundle lists no GPU device"); save(); sys.exit(3)
    src = os.path.join(W, "unsloth")
    try:
        if not os.path.isdir(os.path.join(src, "studio")):
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
        st["studio_commit"] = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
        pb = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "backend_probe.py"), os.path.join(src, "studio")], capture_output=True,
                            text=True, timeout=900, encoding="utf-8", errors="replace")
        open(os.path.join(O, "studio_backend_probe.txt"), "w", encoding="utf-8").write(pb.stdout + pb.stderr)
        mp = os.path.join(md, os.path.basename(K.FILES[0]))
        j = os.path.join(O, "sargv", "sthip.json"); os.makedirs(os.path.dirname(j), exist_ok=True)
        e = K.env_for(hb); e["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                            "--fakebin", os.path.join(hb, "llama-server"), "--model", mp, "--ctx", "0", "--spec", "auto", "--label", "sthip",
                            "--out-json", j], capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace")
        open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
        rj = json.load(open(j, encoding="utf-8"))
        assert r.returncode == 0 and rj.get("argv"), "capture rc %s, no argv" % r.returncode
    except Exception as ex_:  # noqa: BLE001
        st["notes"].append("NOT RUN: studio capture failed: %s" % ex_); save(); log(st["notes"][-1]); sys.exit(3)
    argv = K.clean(rj["argv"])
    env_cap = rj.get("env_added") or {}
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ldp
    env.update({k: v for k, v in env_cap.items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_", "RADV_", "MESA_"))})
    files = [os.path.join(md, os.path.basename(f)) for f in K.FILES[:2]]
    cmd = [os.path.join(hb, "llama-server"), "-m", files[0], "--host", "127.0.0.1", "--port", str(PORT)] + argv
    st["studio"] = {"argv_raw": rj["argv"], "env_added": env_cap, "argv_used": cmd,
                    "env_used": {k: env[k] for k in env if k == "LD_LIBRARY_PATH" or k in env_cap}}
    for f in files:  # page-cache pre-read (not timed), as h8bench does
        with open(f, "rb") as fh:
            while fh.read(1 << 24):
                pass
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    prompt = P["rounds"][0]["pp8k"] + "\n\nReply with one word."  # identical text in every run
    st["prompt_chars"] = len(prompt); save()
    return cmd, env, prompt


def traced(tag, rp, flag_sets, cmd, env, prompt, O, td):
    """One rocprofv3-traced fresh-server run into td (flag-set fallback as r169). Returns the run dict (csv / db lists)."""
    res = None
    for name, fl in flag_sets:
        shutil.rmtree(td, ignore_errors=True); os.makedirs(td, exist_ok=True)
        tcmd = [rp] + fl + ["-d", td, "-o", "pp8k", "--"] + cmd
        res = one_run("%s_%s" % (tag, name), tcmd, env, prompt, O, 2400)
        res["flag_set"] = name
        res["csv"] = sorted(os.path.relpath(x, O) for x in glob.glob(os.path.join(td, "**", "*.csv"), recursive=True))
        res["db"] = sorted(os.path.relpath(x, O) for x in glob.glob(os.path.join(td, "**", "*.db"), recursive=True))
        txt = open(os.path.join(O, res["log"]), encoding="utf-8", errors="replace").read()
        refused = res.get("status") == "no_server" and re.search(r"unrecognized arguments|invalid choice|error: argument", txt)
        if refused:
            res["refused"] = refused.group(0); continue
        break
    if res.get("status") == "ok" and not any(x.endswith("kernel_trace.csv") for x in res["csv"]) and res["db"]:
        conv = shutil.which("rocpd") or "/opt/rocm/bin/rocpd"
        if os.path.exists(conv):
            rc = subprocess.run([conv, "convert", "-i", *[os.path.join(O, d) for d in res["db"]], "--output-format", "csv", "-d", td],
                                capture_output=True, text=True, timeout=1800)
            res["rocpd_convert"] = "rc %s %s" % (rc.returncode, (rc.stdout + rc.stderr)[-500:])
        res["csv"] = sorted(os.path.relpath(x, O) for x in glob.glob(os.path.join(td, "**", "*.csv"), recursive=True))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--untraced-reps", type=int, default=2)
    ap.add_argument("--bins", default="", help="llama-server directory to use instead of the r14.2 prebuilt (a local build)")
    ap.add_argument("--lib-dir", action="append", default=[], help="extra LD_LIBRARY_PATH entry after --bins (repeatable)")
    ap.add_argument("--env", action="append", default=[], help="K=V passed to every server run (K= unsets K); repeatable")
    a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    st = {"tag": K.TAG, "rev": K.REV, "notes": [], "outcome": "NOT_RUN"}
    sp = os.path.join(O, "status.json")
    save = lambda: json.dump(st, open(sp, "w", encoding="utf-8"), indent=1)  # noqa: E731
    save()
    rp = find_rocprof(); st["rocprofv3"] = rp
    if not rp:
        st["notes"].append("NOT RUN: rocprofv3 not on PATH nor /opt/rocm*/bin"); save(); log(st["notes"][-1]); sys.exit(3)
    flag_sets, st["rocprofv3_help_flags"] = accepted_flags(rp, O); save()
    cmd, env, prompt = setup(W, O, st, save, bins_fn=(lambda: os.path.abspath(a.bins)) if a.bins else None, lib_dirs=a.lib_dir)
    st["env_extra"] = parse_env(a.env); env = apply_env(env, st["env_extra"]); save()
    runs = {"untraced": [], "traced": None, "clock_note": "t_start/t_end = clocks immediately before / after the HTTP request"}
    for i in range(a.untraced_reps):
        runs["untraced"].append(one_run("untraced_r%d" % i, cmd, env, prompt, O, 1500))
    td = os.path.join(O, "rocprof")
    tr = runs["traced"] = traced("traced", rp, flag_sets, cmd, env, prompt, O, td)
    json.dump(runs, open(os.path.join(O, "run.json"), "w", encoding="utf-8"), indent=1)
    st["traced_flag_set"] = tr.get("flag_set"); st["traced_status"] = tr.get("status")
    if not any(x.endswith("kernel_trace.csv") for x in tr["csv"]):
        st["outcome"] = "FAILED"; st["notes"].append("traced run %s, no kernel_trace.csv (csv: %s)" % (tr.get("status"), tr["csv"][:10]))
        save(); log(json.dumps(st)[:3000]); sys.exit(4)
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ_rocprof.py"), "--trace-dir", td, "--run", os.path.join(O, "run.json"),
                        "--out", os.path.join(O, "summ_rocprof")], capture_output=True, text=True, encoding="utf-8", errors="replace")
    open(os.path.join(O, "summ_rocprof.log"), "w", encoding="utf-8").write(r.stdout + r.stderr)
    log("\n" + r.stdout[-8000:] + r.stderr[-3000:])
    try:
        sj = json.load(open(os.path.join(O, "summ_rocprof.json"), encoding="utf-8"))
        st["outcome"] = sj.get("verdict", "VOID"); st["summ_reasons"] = sj.get("void_reasons")
    except Exception as e:  # noqa: BLE001
        st["outcome"] = "VOID"; st["notes"].append("summ_rocprof failed: %s" % e)
    save(); log("status", json.dumps(st)[:3000])
    print("=== ROCPROF_PP8K DONE %s ===" % st["outcome"], flush=True)
    sys.exit({"OK": 0, "VOID": 5}.get(st["outcome"], 4))


if __name__ == "__main__":
    main()
