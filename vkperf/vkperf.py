#!/usr/bin/env python3
"""vkperf.py: Inkling-2-Mini UD-Q4_K_XL pp8k per-op Vulkan profile (GGML_VK_PERF_LOGGER) on one AMD CI gfx1151 runner.

Stdlib only; no token is used or sent. Binaries: unslothai/llama.cpp release b13171-mix-8dc11a8 (r14) Vulkan asset for this OS,
sha256 = the release's llama-prebuilt-sha256.json. Model: unsloth/Inkling-2-Mini-GGUF @ 8078d149 (anonymous HF, sha256 = LFS oid).

Arms, in order, one process each, all on Vulkan0:
  warm    llama-bench -p 512 -r 1                              untimed warm-up launch (pipeline compile, page cache)
  off_a   llama-bench -p 8192 -n 0 -r 3                        logger OFF
  on      llama-bench -p 8192 -n 0 -r 1, GGML_VK_PERF_LOGGER=1 (its warm-up prompt + 1 timed rep = 2 profiled prompts)
  off_b   llama-bench -p 8192 -n 0 -r 3                        logger OFF (bracket: A/A drift of off_a vs off_b)
  srv_off Studio's recorded Vulkan llama-server argv for this OS (dspark drafter included), pp512 warm + 2 x pp8k chat requests
  srv_on  same with GGML_VK_PERF_LOGGER=1, per-request byte slices of the log summarized
bench common: -fa on -ngl 99 -b 2048 -ub 512 -dev Vulkan0 (+ -t 2 on Windows): Studio passes no -b/-ub (defaults 2048/512),
--flash-attn on, -ngl -1, --threads 2 on Windows only.

  python -u vkperf.py --work DIR --os linux|windows [--budget-min 50] [--skip-server] [--dry FAKEBIN]
Exit 0 = result written (verdict in out/vkperf_status.json), 3 = VOID gate failed.
"""
import argparse, hashlib, json, math, os, shutil, signal, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vkperf_summ as S  # noqa: E402

for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
for k in [k for k in os.environ if k.startswith("GGML_VK_")]:
    os.environ.pop(k)
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
TAG = "b13171-mix-8dc11a8"
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % TAG
ASSET = {"linux": ("app-b13171-mix-8dc11a8-linux-x64-vulkan.tar.gz", "95b61ca2068f6572032018b0ac28f068f73b533c2973a4fb20bd675f1e115fc4"),
         "windows": ("app-b13171-mix-8dc11a8-windows-x64-vulkan.zip", "f979bee6d93c58842e2b2e7733e0fbe7c21e5f6ea3faa15eeae056aa816930b2")}
INK = "unsloth/Inkling-2-Mini-GGUF"
INKR = "8078d149286eec7193795413b9e0643da6d11fa1"
MODEL = ("Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17629760736)
DRAFT = ("dspark-Inkling-2-Mini-Q8_0_Old.gguf", "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773", 402278560)
PP, UB, B = 8192, 512, 2048
GPP = math.ceil(PP / UB)
PORT = int(os.environ.get("VKPERF_PORT", "18431"))
# Studio's Vulkan llama-server argv for Inkling-2-Mini UD-Q4_K_XL on gfx1151, as captured (plan-only, Studio's real route) in
# outputs/h2h_fleet5_amd/ci_l2_nocand/f3-l2/plan.json (Linux, arm U_r10v = Rvk 510 pp8k) and ci_w2/f3-w2/plan.json (Windows, Rvk 574);
# the Windows one equals row 87's temp/b4/b87/b87a-w/sargv/vk_unset.json. -m/--host/--port/--alias/--slot-save-path/--api-key-file dropped.
STUDIO = {
    "linux": ["--parallel", "1", "--flash-attn", "on", "--no-context-shift", "-c", "600064", "--cache-ram", "17103",
              "--video-fps", "1", "--video-timestamp-interval", "2000", "-ngl", "-1", "--fit", "off", "--metrics", "--jinja",
              "--verbosity", "4", "--model-draft", "{DRAFT}", "--spec-type", "draft-dspark", "--spec-draft-n-max", "2",
              "--spec-draft-n-ubatch", "64", "--no-spec-draft-backend-sampling", "--chat-template-kwargs",
              "{\"reasoning_effort\": \"high\"}", "--device", "Vulkan0"],
    "windows": ["--parallel", "1", "--flash-attn", "on", "--no-context-shift", "-c", "576256",
                "--video-fps", "1", "--video-timestamp-interval", "2000", "-ngl", "-1", "--fit", "off", "--metrics", "--threads", "2",
                "--jinja", "--verbosity", "4", "--model-draft", "{DRAFT}", "--spec-type", "draft-dspark", "--spec-draft-n-max", "2",
                "--spec-draft-n-ubatch", "64", "--no-spec-draft-backend-sampling", "--chat-template-kwargs",
                "{\"reasoning_effort\": \"high\"}", "--device", "Vulkan0"]}
DEV_OK = ("8060s", "gfx1151")
T0 = time.time()
DRY = None


def log(*a):
    print(time.strftime("%H:%M:%S"), "[%5.0fs]" % (time.time() - T0), *a, flush=True)


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return "have %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if DRY:
        src = os.path.join(DRY, "dl", os.path.basename(dest))
        shutil.copy(src, dest) if os.path.exists(src) else open(dest, "wb").write(b"GGUF-fake")
        open(dest + ".ok", "w").close()
        return "DRY %s" % os.path.basename(dest)
    last = None
    for _ in range(6):
        try:
            h = hashlib.sha256(); n = 0; t = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD got %s want %s" % (h.hexdigest(), sha); continue
            open(dest + ".ok", "w").close()
            return "SHA_OK %s %s (%.2f GB in %.0f s)" % (os.path.basename(dest), sha[:12], n / 1e9, time.time() - t)
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def unpack(arc, dest):
    if DRY:
        return DRY
    os.makedirs(dest, exist_ok=True)
    (zipfile.ZipFile(arc).extractall if arc.endswith(".zip") else tarfile.open(arc).extractall)(dest)
    return os.path.dirname(next(os.path.join(r, "llama-bench" + EXE) for r, _, fs in os.walk(dest) if "llama-bench" + EXE in fs))


def env_for(d, extra=None):
    e = dict(os.environ)
    if WIN:
        e["PATH"] = d + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = d + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    e.update(extra or {})
    return e


def tool(d, name):
    return os.path.join(d, name + EXE)


def run(argv, d, out_path, err_path, extra_env=None, timeout=1800):
    log("RUN", " ".join(argv), extra_env or "")
    t = time.time()
    with open(out_path, "wb") as fo, open(err_path, "wb") as fe:
        try:
            p = subprocess.run(argv, stdout=fo, stderr=fe, env=env_for(d, extra_env), timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return rc, time.time() - t


def bench_rows(path):
    rows = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return rows


def http(path, body=None, timeout=5):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def chat(text):
    body = {"messages": [{"role": "user", "content": text + "\n\nReply with one word."}], "max_tokens": 2, "temperature": 0,
            "top_p": 1, "seed": 1, "stream": False, "cache_prompt": False}
    t = time.time()
    st, raw = http("/v1/chat/completions", body, timeout=1800)
    j = json.loads(raw)
    tm = j.get("timings") or {}
    return {"wall": round(time.time() - t, 3), "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
            "srv_pp": tm.get("prompt_per_second"), "usage": j.get("usage")}


def server_arm(name, d, O, model, draft, osn, prompts, logger, deadline):
    argv = [tool(d, "llama-server"), "-m", model, "--host", "127.0.0.1", "--port", str(PORT)] + \
           [x.replace("{DRAFT}", draft) for x in STUDIO[osn]]
    lp = os.path.join(O, "srv_%s.log" % name)
    log("SERVER", name, " ".join(argv))
    extra = {"GGML_VK_PERF_LOGGER": "1"} if logger else {}
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    fl = open(lp, "wb")
    p = subprocess.Popen(argv, stdout=fl, stderr=subprocess.STDOUT, env=env_for(d, extra), **kw)
    res = {"arm": name, "argv": argv, "logger": logger, "reqs": []}
    try:
        t = time.time(); ok = False
        while time.time() - t < 900 and time.time() < deadline:
            if p.poll() is not None:
                break
            try:
                if http("/health")[0] == 200:
                    ok = True; break
            except Exception:
                pass
            time.sleep(2)
        res["load_s"] = round(time.time() - t, 1)
        if not ok:
            res["error"] = "server not healthy (rc %s)" % p.poll(); return res
        for tag, txt in (("pp512_warm", prompts["pp512"]), ("pp8k_1", prompts["pp8k"]), ("pp8k_2", prompts["pp8k"])):
            if time.time() > deadline:
                res["error"] = "budget"; break
            fl.flush(); a = os.path.getsize(lp)
            r = chat(txt); time.sleep(1.5); fl.flush()
            r.update(tag=tag, from_byte=a, to_byte=os.path.getsize(lp))
            res["reqs"].append(r); log(name, tag, json.dumps({k: r[k] for k in ("prompt_n", "srv_pp", "wall")}))
    except Exception as e:
        res["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        try:
            if WIN:
                p.send_signal(signal.CTRL_BREAK_EVENT); p.wait(20)
            else:
                os.killpg(p.pid, signal.SIGTERM); p.wait(20)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        fl.close()
    return res


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", choices=("linux", "windows"), required=True)
    ap.add_argument("--budget-min", type=float, default=50)
    ap.add_argument("--skip-server", action="store_true")
    ap.add_argument("--dry", default=None, help="dir with fake llama-bench / llama-server (local harness test)")
    a = ap.parse_args()
    DRY = a.dry
    W = a.work; O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    deadline = T0 + a.budget_min * 60
    st = {"tag": TAG, "os": a.os, "model": "%s@%s/%s" % (INK, INKR, MODEL[0]), "model_sha256": MODEL[1], "void": [], "warn": [], "arms": {}}

    def done(rc):
        st["verdict"] = "VOID" if st["void"] else ("OK" if not st["warn"] else "OK_WITH_WARNINGS")
        st["elapsed_s"] = round(time.time() - T0)
        json.dump(st, open(os.path.join(O, "vkperf_status.json"), "w", encoding="utf-8"), indent=1)
        log("VERDICT", st["verdict"], st["void"], st["warn"])
        return rc

    # 1. binaries
    asset, asha = ASSET[a.os]
    try:
        log(fetch(REL + asset, os.path.join(W, "dl", asset), asha))
        d = unpack(os.path.join(W, "dl", asset), os.path.join(W, "bins", "vk"))
    except Exception as e:
        st["void"].append("asset: %s" % e); return done(3)
    st["asset"] = {"name": asset, "sha256": asha, "dir": d}
    ver = ""
    for args in (["--version"], ["--list-devices"]):
        try:
            r = subprocess.run([tool(d, "llama-server")] + args, capture_output=True, text=True, env=env_for(d), timeout=300,
                               encoding="utf-8", errors="replace")
            ver += "$ llama-server %s (rc %s)\n%s\n" % (" ".join(args), r.returncode, r.stdout + r.stderr)
        except Exception as e:
            ver += "$ llama-server %s: %s\n" % (" ".join(args), e)
    open(os.path.join(O, "version_vk.txt"), "w", encoding="utf-8").write(ver)
    log(ver[-1500:])
    devl = [ln for ln in ver.splitlines() if "Vulkan0" in ln or "ggml_vulkan: 0 =" in ln]
    st["device_lines"] = devl
    if not any(any(k in ln.lower() for k in DEV_OK) for ln in devl):
        st["void"].append("Vulkan0 is not a Radeon 8060S / gfx1151: %s" % devl); return done(3)
    # 2. model (sha256 = LFS oid)
    try:
        mdir = os.path.join(W, "m"); open(os.path.join(O, "models_root.txt"), "w", encoding="utf-8").write(mdir)
        for fn, sha, size in (MODEL, DRAFT):
            log(fetch("https://huggingface.co/%s/resolve/%s/%s" % (INK, INKR, fn), os.path.join(mdir, fn), sha))
    except Exception as e:
        st["void"].append("model: %s" % e); return done(3)
    model, draft = os.path.join(mdir, MODEL[0]), os.path.join(mdir, DRAFT[0])
    # 3. llama-bench arms
    common = ["-m", model, "-n", "0", "-fa", "on", "-ngl", "99", "-b", str(B), "-ub", str(UB), "-dev", "Vulkan0", "-o", "jsonl"]
    if a.os == "windows":
        common += ["-t", "2"]
    arms = [("warm", ["-p", "512", "-r", "1"], {}), ("off_a", ["-p", str(PP), "-r", "3"], {}),
            ("on", ["-p", str(PP), "-r", "1"], {"GGML_VK_PERF_LOGGER": "1"}), ("off_b", ["-p", str(PP), "-r", "3"], {})]
    for name, extra, env in arms:
        if time.time() > deadline - 120:
            st["warn"].append("budget: arm %s not run" % name); break
        jo, je = os.path.join(O, "bench_%s.jsonl" % name), os.path.join(O, "bench_%s.err.log" % name)
        rc, sec = run([tool(d, "llama-bench")] + common + extra, d, jo, je, env)
        rows = bench_rows(jo)
        r = rows[0] if rows else {}
        arm = {"rc": rc, "sec": round(sec, 1), "env": env, "avg_ts": r.get("avg_ts"), "stddev_ts": r.get("stddev_ts"),
               "samples_ts": r.get("samples_ts"), "samples_ns": r.get("samples_ns"), "n_prompt": r.get("n_prompt"),
               "n_ubatch": r.get("n_ubatch"), "flash_attn": r.get("flash_attn"), "backends": r.get("backends"),
               "gpu_info": r.get("gpu_info"), "build_commit": r.get("build_commit"), "model_type": r.get("model_type")}
        st["arms"][name] = arm
        log("ARM", name, json.dumps({k: arm[k] for k in ("rc", "sec", "avg_ts", "stddev_ts", "backends", "gpu_info")}))
        if rc != 0 or not rows:
            st["void"].append("bench %s rc %s, %d rows (see %s)" % (name, rc, len(rows), os.path.basename(je)))
            return done(3)
        if "vulkan" not in str(r.get("backends", "")).lower():
            st["void"].append("bench %s backends=%r (not Vulkan)" % (name, r.get("backends"))); return done(3)
    # 4. profile + overhead
    on = st["arms"].get("on")
    if on:
        wall_ms = (sum(on["samples_ns"]) / len(on["samples_ns"]) / 1e6) if on.get("samples_ns") else None
        prof = S.summarize(open(os.path.join(O, "bench_on.err.log"), encoding="utf-8", errors="replace").read(),
                           min_n=256, gpp=GPP, prompt_tokens=PP, wall_ms=wall_ms, top=30)
        st["profile_bench"] = prof
        open(os.path.join(O, "profile_bench.md"), "w", encoding="utf-8").write(
            S.to_md(prof, "llama-bench pp%d ub%d fa on, logger ON (%s)" % (PP, UB, a.os)))
        if prof.get("status") != "OK":
            st["void"].append("perf logger printed no prompt-sized graph (blocks %s, widths %s)" % (prof["n_blocks"], prof["widths"]))
        elif abs(prof["prompts_est"] - 2.0) > 1e-6:
            st["warn"].append("profiled prompts %.3f, expected 2 (warm-up + 1 rep): per-prompt numbers still averaged" % prof["prompts_est"])
    offs = [st["arms"][k]["avg_ts"] for k in ("off_a", "off_b") if k in st["arms"] and st["arms"][k].get("avg_ts")]
    if on and on.get("avg_ts") and offs:
        base = sum(offs) / len(offs)
        ov = {"off_a": offs[0], "off_b": offs[-1], "on": on["avg_ts"], "on_over_off": round(on["avg_ts"] / base, 4),
              "aa_off_b_over_off_a": round(offs[-1] / offs[0], 4)}
        st["logger_overhead"] = ov
        if abs(ov["aa_off_b_over_off_a"] - 1) > 0.03:
            st["warn"].append("A/A off_b/off_a = %.3f (>3%%): drift, overhead and tok/s are approximate" % ov["aa_off_b_over_off_a"])
    # 5. Studio-argv server arms
    if a.skip_server:
        st["warn"].append("server arms skipped (--skip-server)")
    elif time.time() > deadline - 12 * 60:
        st["warn"].append("server arms skipped (budget)")
    else:
        prompts = json.load(open(os.path.join(HERE, "prompts_pp.json"), encoding="utf-8"))
        for name, lg in (("srv_off", False), ("srv_on", True)):
            r = server_arm(name, d, O, model, draft, a.os, prompts, lg, deadline)
            st["arms"][name] = r
            if r.get("error"):
                st["warn"].append("%s: %s" % (name, r["error"]))
            if lg:
                lp = os.path.join(O, "srv_%s.log" % name)
                for q in r["reqs"]:
                    if not q["tag"].startswith("pp8k"):
                        continue
                    n = q.get("prompt_n") or PP
                    wall = q.get("prompt_ms")
                    # 8874-token chat prompt = 17 full ubatches + a 170-token tail graph; the dspark drafter's graphs are 64 wide
                    rem = n % UB
                    mn, gpp = (min(256, rem), n // UB + 1) if rem > 64 else (256, n // UB)
                    pr = S.summarize(S.read_slice(lp, q["from_byte"], q["to_byte"]), min_n=mn, gpp=gpp,
                                     prompt_tokens=n, wall_ms=wall, top=30)
                    q["profile"] = pr
                    open(os.path.join(O, "profile_%s_%s.md" % (name, q["tag"])), "w", encoding="utf-8").write(
                        S.to_md(pr, "llama-server Studio argv %s, %s (%d tok), logger ON" % (a.os, q["tag"], n)))
        so, sn = st["arms"].get("srv_off", {}), st["arms"].get("srv_on", {})
        pp_off = [q["srv_pp"] for q in so.get("reqs", []) if q["tag"].startswith("pp8k") and q.get("srv_pp")]
        pp_on = [q["srv_pp"] for q in sn.get("reqs", []) if q["tag"].startswith("pp8k") and q.get("srv_pp")]
        if pp_off and pp_on:
            st["server_overhead"] = {"off": pp_off, "on": pp_on, "on_over_off": round((sum(pp_on) / len(pp_on)) / (sum(pp_off) / len(pp_off)), 4)}
    # 6. summary
    L = ["# vkperf %s gfx1151 Vulkan, Inkling-2-Mini UD-Q4_K_XL pp%d (%s)" % (a.os, PP, TAG), "",
         "device: %s" % "; ".join(st.get("device_lines", [])[:2]), ""]
    L += ["| arm | tok/s | sd | backends |", "|---|---|---|---|"]
    for k, v in st["arms"].items():
        if "avg_ts" in v:
            L.append("| %s | %s | %s | %s |" % (k, round(v["avg_ts"] or 0, 1), round(v["stddev_ts"] or 0, 1), v.get("backends")))
    for k in ("srv_off", "srv_on"):
        if k in st["arms"]:
            L.append("| %s (Studio argv, server prompt_per_second) | %s | | load %ss |" % (
                k, [round(q["srv_pp"] or 0, 1) for q in st["arms"][k].get("reqs", [])], st["arms"][k].get("load_s")))
    if "logger_overhead" in st:
        L += ["", "logger overhead (bench): on/off = %.3f, A/A off_b/off_a = %.3f" % (
            st["logger_overhead"]["on_over_off"], st["logger_overhead"]["aa_off_b_over_off_a"])]
    if "server_overhead" in st:
        L.append("logger overhead (server): on/off = %.3f" % st["server_overhead"]["on_over_off"])
    L.append("")
    for fn in sorted(os.listdir(O)):
        if fn.startswith("profile_") and fn.endswith(".md"):
            L += [open(os.path.join(O, fn), encoding="utf-8").read(), ""]
    open(os.path.join(O, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L))
    return done(3 if st["void"] else 0)


if __name__ == "__main__":
    sys.exit(main())
