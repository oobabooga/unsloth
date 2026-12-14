#!/usr/bin/env python3
"""i23388 Windows HIP gfx1151 job driver: fetch the two llama.cpp Windows ROCm zips + the public Qwen4-35B-A3B
UD-Q4_K_M GGUF (sha256 verified), list devices, build the arm plan, run bench_depth.py, write summary.md.

  python run.py --work DIR [--bench-budget-min 95]
Everything lands under DIR\\out (uploaded). No token is used anywhere (anonymous downloads)."""
import argparse, concurrent.futures as cf, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
T0 = time.time()
EXE = ".exe" if os.name == "nt" else ""
REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
HFB = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/%s/UD-Q4_K_M/" % REV
GGUF = [("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 23664328800, "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433"),
        ("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", 11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")]
ZIPS = {"unsloth": ("https://github.com/unslothai/llama.cpp/releases/download/b13146-mix-b2e591c/"
                    "app-b13146-mix-b2e591c-windows-x64-rocm-gfx1151.zip",
                    "4b8163a5e9dd62042178179751128115373bcf4d9e6b6ff4f5a3f5724cccc9a3"),
        "upstream": ("https://github.com/ggml-org/llama.cpp/releases/download/b13099/llama-b13099-bin-win-rocm-10.0-x64.zip",
                     "faf601c51194b36396781d0068466c11a191ad3dc9a0879a4dec4e6df3dd019b")}
BASE = ["--parallel", "2", "--flash-attn", "on", "--no-context-shift", "-c", "143616", "--ubatch-size", "1024", "--fit", "on",
        "--kv-unified", "--fit-target", "992", "--jinja", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        "--spec-draft-sampling", "probabilistic", "--reasoning", "on", "--ctx-checkpoints", "12", "--moe-cache-mib", "auto",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]


def log(*a):
    print("[%s +%ds]" % (time.strftime("%H:%M:%S"), int(time.time() - T0)), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, want):
    t = time.time()
    for i in range(3):
        r = subprocess.run(["curl", "-fL", "--retry", "8", "--retry-delay", "10", "-sS", "-o", str(dest), url],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            dl = round(time.time() - t)
            h = sha256(dest)
            if h == want:
                return {"file": dest.name, "ok": True, "dl_s": dl, "total_s": round(time.time() - t), "bytes": dest.stat().st_size}
            log("SHA_BAD", dest.name, h)
        else:
            log("DL_FAIL", dest.name, r.returncode, r.stderr[-300:])
    return {"file": dest.name, "ok": False, "total_s": round(time.time() - t)}


def drop_groups(argv, names):
    """argv without each flag in `names` and the values following it (tokens up to the next --flag / -x)."""
    out, skip = [], False
    for tok in argv:
        if re.match(r"^--?[A-Za-z]", tok):
            skip = tok in names
        if not skip:
            out.append(tok)
    return out


def flags_of(argv):
    return [t for t in argv if re.match(r"^--?[A-Za-z]", t)]


def tool(cmd, env, timeout=180):
    try:
        r = subprocess.run([str(c) for c in cmd], env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
    except Exception as e:
        return "err", repr(e)


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 2) if xs else None


def summarize(out, meta):
    rows = [json.loads(l) for l in open(out / "bench" / "rows.jsonl", encoding="utf-8") if l.strip()] \
        if (out / "bench" / "rows.jsonl").is_file() else []
    arms = [a["name"] for a in meta["arms"]]
    depths = sorted({c["L"] for r in rows for c in r.get("cells", []) if "L" in c})
    cell = {}
    for r in rows:
        for c in r.get("cells", []):
            if c.get("tg_tps") is not None:
                cell.setdefault((r["arm"], c["L"]), []).append((r["round"], c))
    L = ["# i23388: Qwen4-35B-A3B UD-Q4_K_M decode vs context depth, Windows 11 HIP, gfx1151 (Radeon 8060S, RDNA 3.5 iGPU)", "",
         "NOT gfx1201 (RX 9070 XT). " + ("16 GB card emulated: --fit-target %s MiB of %s MiB total in every arm; --moe-cache-mib %s. " % (meta["fit_target"], meta.get("device_total_mib"), meta.get("cache_mib", "auto")) if meta.get("fit_target") else "Unified memory iGPU: no 16 GB spill. ") + "1 request per (arm, depth, round), 256 greedy tokens, thinking off.", "",
         "Devices (unsloth b13146-mix-b2e591c): `%s`" % meta.get("dev_unsloth", "?"),
         "Devices (upstream b13099): `%s`" % meta.get("dev_upstream", "?"), "",
         "## Decode tok/s (median over rounds; each value r<round>=x)", "",
         "| arm | " + " | ".join(str(d) for d in depths) + " |", "|---|" + "---|" * len(depths)]
    for a in arms:
        cs = []
        for d in depths:
            v = cell.get((a, d), [])
            cs.append("%s (%s)" % (med([c["tg_tps"] for _, c in v]), ", ".join("r%d=%.2f" % (k, c["tg_tps"]) for k, c in v)) if v else "-")
        L.append("| %s | %s |" % (a, " | ".join(cs)))
    for title, key in (("Prefill tok/s (median)", "pp_tps"), ("MTP acceptance draft_n_accepted/draft_n (median)", "acc"),
                       ("prompt_n (median)", "prompt_n")):
        L += ["", "## " + title, "", "| arm | " + " | ".join(str(d) for d in depths) + " |", "|---|" + "---|" * len(depths)]
        for a in arms:
            L.append("| %s | %s |" % (a, " | ".join(str(med([c.get(key) for _, c in cell.get((a, d), [])]) if cell.get((a, d)) else "-")
                                                      for d in depths)))
    aa = meta.get("aa", ("Q8", "Q8b"))
    L += ["", "## A/A (%s vs %s, same argv) decode spread" % aa, ""]
    for d in depths:
        q, qb = [c["tg_tps"] for _, c in cell.get((aa[0], d), [])], [c["tg_tps"] for _, c in cell.get((aa[1], d), [])]
        allv = q + qb
        if allv:
            L.append(("- L=%d: " + aa[0] + " %s, " + aa[1] + " %s, spread %.1f%% of median") % (d, q, qb, 100 * (max(allv) - min(allv)) / statistics.median(allv)))
    L += ["", "## Server log extracts (buffers, splits, fit) per arm, round 0 (else first run)", ""]
    seen = set()
    LOADRE = re.compile(r"buffer size|MoE cache|moe_cache|moe cache|lookups|cannot map|failed to map|copied|offloaded|"
                        r"graph splits|fit|CPU_Mapped|type_k|n_ctx", re.I)
    for r in sorted(rows, key=lambda r: r.get("round", 9)):
        if r["arm"] in seen:
            continue
        seen.add(r["arm"])
        lp = out / "bench" / ("srv_%s_r%d.log" % (r["arm"], r["round"]))
        keep, dd = [], set()
        try:
            for l in open(lp, encoding="utf-8", errors="replace"):
                if "print_timing" in l or not LOADRE.search(l):
                    continue
                k = re.sub(r"^[\d.]+ ", "", l.rstrip())[:260]
                if k not in dd:
                    dd.add(k); keep.append(k)
        except OSError:
            keep = r.get("log", [])
        L += ["### %s r%s (load %ss, rc %s)" % (r["arm"], r["round"], r.get("load_s"), r.get("rc")), "```"] + keep[:70] + ["```"]
    errs = [r for r in rows if r.get("error")] + [dict(c, arm=r["arm"], round=r["round"]) for r in rows for c in r.get("cells", [])
                                                  if c.get("error") or c.get("skipped")]
    if errs:
        L += ["", "## Errors / skips", ""] + ["- %s r%s L=%s: %s" % (e.get("arm"), e.get("round"), e.get("L", "-"),
                                                                    e.get("error") or e.get("skipped")) for e in errs]
    L += ["", "Arms argv:", ""] + ["- %s: `%s` env %s" % (a["name"], " ".join(a["argv"][3:]), a.get("env")) for a in meta["arms"]]
    if meta.get("dropped"):
        L += ["", "Dropped: " + "; ".join(meta["dropped"])]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


def spill16(a, out, meta, bins, model, env):
    """16 GB discrete-card emulation: --fit-target = device total - 16000 MiB, identical in every arm; -lv 4."""
    devs = (out / "devices_unsloth.txt").read_text(encoding="utf-8")
    m = re.search(r"ROCm0:.*\((\d+) MiB, (\d+) MiB free\)", devs)
    if not m:
        log("FATAL: no ROCm0 total in --list-devices"); return 3
    fitt = str(int(m.group(1)) - 16000)
    meta["fit_target"] = fitt; meta["device_total_mib"] = int(m.group(1)); meta["device_free_mib"] = int(m.group(2))
    log("spill16: device total", m.group(1), "free", m.group(2), "-> --fit-target", fitt)
    q8 = list(BASE); q8[q8.index("--fit-target") + 1] = fitt
    q8 += ["-lv", "4"]
    noc = drop_groups(q8, {"--moe-cache-mib"})
    f16 = drop_groups(q8, {"--cache-type-k", "--cache-type-v"})
    f16noc = drop_groups(f16, {"--moe-cache-mib"})
    us, e = str(bins["unsloth"][0]), bins["unsloth"][1]
    P = {"PATH": e["PATH"]}
    M0 = dict(P, LLAMA_MOE_CACHE_MATERIALIZE="0")
    arms = [{"name": "A", "argv": [us, "-m", model] + q8, "env": M0, "unset": []},
            {"name": "B", "argv": [us, "-m", model] + noc, "env": P, "unset": ["LLAMA_MOE_CACHE_MATERIALIZE"]},
            {"name": "C", "argv": [us, "-m", model] + f16, "env": M0, "unset": []},
            {"name": "D", "argv": [us, "-m", model] + f16noc, "env": P, "unset": ["LLAMA_MOE_CACHE_MATERIALIZE"]},
            {"name": "E", "argv": [us, "-m", model] + q8, "env": P, "unset": ["LLAMA_MOE_CACHE_MATERIALIZE"]},
            {"name": "A2", "argv": [us, "-m", model] + q8, "env": M0, "unset": []}]
    plan = {"rounds": 2, "depths": [8192, 65536], "gen": 256, "budget_min": a.bench_budget_min, "arms": arms}
    meta["arms"] = [dict(x) for x in arms]
    json.dump(plan, open(out / "plan.json", "w", encoding="utf-8"), indent=1)
    json.dump(meta, open(out / "meta.json", "w", encoding="utf-8"), indent=1, default=str)
    r = subprocess.run([sys.executable, "-u", str(HERE / "bench_depth.py"), str(out / "plan.json"), str(out / "bench")], env=env)
    log("bench rc", r.returncode)
    for x in meta["arms"]:
        x.pop("env", None)
    meta["aa"] = ("A", "A2")
    summarize(out, meta)
    return r.returncode


ENG = re.compile(r"moe.?cache|lookups|copied|cannot map|failed to map", re.I)


def probe_cache(argv, env, logp):
    """Start the server once, wait for health or exit, stop it by PID; return (engaged, lines)."""
    import urllib.request
    fh = open(logp, "w", encoding="utf-8", errors="replace")
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    p = subprocess.Popen(argv + ["--port", "18489", "--host", "127.0.0.1"], stdout=fh, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, **kw)
    t0, ok = time.time(), False
    while time.time() - t0 < 600 and p.poll() is None:
        try:
            ok = urllib.request.urlopen("http://127.0.0.1:18489/health", timeout=2).status == 200
        except Exception:
            ok = False
        if ok:
            break
        time.sleep(1)
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(60)
        except Exception:
            p.kill(); p.wait(60)
    fh.close()
    lines = [re.sub(r"^[\d.]+ ", "", l.rstrip())[:300] for l in open(logp, encoding="utf-8", errors="replace")
             if ENG.search(l) and "print_timing" not in l]
    refused = any(re.search(r"not using a MoE cache|does not fit", l, re.I) for l in lines)
    real = [l for l in lines if not re.search(r"getting device memory data with a MoE cache", l, re.I)]
    # engaged = server came up and the cache was not refused (the refusal wording is known from run 2); the lines are reported verbatim
    return (ok and not refused), lines, ok


def cache16(a, out, meta, bins, model, env):
    """16 GB emulation + explicit --moe-cache-mib N (4000, else 2500): H (MATERIALIZE=0), H2 (A/A), M (unset), P (no cache), F (f16, no cache)."""
    devs = (out / "devices_unsloth.txt").read_text(encoding="utf-8")
    m = re.search(r"ROCm0:.*\((\d+) MiB, (\d+) MiB free\)", devs)
    if not m:
        log("FATAL: no ROCm0 total in --list-devices"); return 3
    fitt = str(int(m.group(1)) - 16000)
    meta.update(fit_target=fitt, device_total_mib=int(m.group(1)), device_free_mib=int(m.group(2)))
    q8 = list(BASE); q8[q8.index("--fit-target") + 1] = fitt
    q8 += ["-lv", "4"]
    noc = drop_groups(q8, {"--moe-cache-mib"})
    f16noc = drop_groups(noc, {"--cache-type-k", "--cache-type-v"})
    us, e = str(bins["unsloth"][0]), bins["unsloth"][1]
    P = {"PATH": e["PATH"]}
    M0 = dict(P, LLAMA_MOE_CACHE_MATERIALIZE="0")
    penv = dict(env, **M0)
    chosen = None
    meta["cache_probe"] = {}
    for n in ("4000", "2500"):
        wc = list(q8); wc[wc.index("--moe-cache-mib") + 1] = n
        eng, lines, ok = probe_cache([us, "-m", model] + wc, penv, out / ("probe_cache_%s.log" % n))
        meta["cache_probe"][n] = {"engaged": eng, "server_ok": ok, "lines": lines}
        log("cache probe --moe-cache-mib", n, "engaged" if eng else "NOT engaged", "server_ok", ok)
        for l in lines:
            log("   ", l)
        if eng:
            chosen = n; break
    meta["cache_mib"] = chosen
    json.dump(meta, open(out / "meta.json", "w", encoding="utf-8"), indent=1, default=str)
    if not chosen:
        (out / "summary.md").write_text("# i23388 cache16: the MoE cache did not engage at 4000 or 2500 MiB; no timed arms\n\n"
                                        + "\n".join("## %s MiB (server ok %s)\n```\n%s\n```" % (k, v["server_ok"], "\n".join(v["lines"]))
                                                     for k, v in meta["cache_probe"].items()) + "\n", encoding="utf-8")
        print((out / "summary.md").read_text(encoding="utf-8"), flush=True)
        return 4
    wc = list(q8); wc[wc.index("--moe-cache-mib") + 1] = chosen
    arms = [{"name": "H", "argv": [us, "-m", model] + wc, "env": M0, "unset": []},
            {"name": "M", "argv": [us, "-m", model] + wc, "env": P, "unset": ["LLAMA_MOE_CACHE_MATERIALIZE"]},
            {"name": "P", "argv": [us, "-m", model] + noc, "env": P, "unset": ["LLAMA_MOE_CACHE_MATERIALIZE"]},
            {"name": "F", "argv": [us, "-m", model] + f16noc, "env": P, "unset": ["LLAMA_MOE_CACHE_MATERIALIZE"]},
            {"name": "H2", "argv": [us, "-m", model] + wc, "env": M0, "unset": []}]
    plan = {"rounds": 2, "depths": [8192, 65536], "gen": 256, "budget_min": a.bench_budget_min, "arms": arms}
    meta["arms"] = [dict(x) for x in arms]
    json.dump(plan, open(out / "plan.json", "w", encoding="utf-8"), indent=1)
    r = subprocess.run([sys.executable, "-u", str(HERE / "bench_depth.py"), str(out / "plan.json"), str(out / "bench")], env=env)
    log("bench rc", r.returncode)
    for x in meta["arms"]:
        x.pop("env", None)
    meta["aa"] = ("H", "H2")
    json.dump(meta, open(out / "meta.json", "w", encoding="utf-8"), indent=1, default=str)
    summarize(out, meta)
    with open(out / "summary.md", "a", encoding="utf-8") as f:
        f.write("\n## Cache probe (--moe-cache-mib chosen: %s)\n" % chosen)
        for k, v in meta["cache_probe"].items():
            f.write("\n### %s MiB: engaged %s\n```\n%s\n```\n" % (k, v["engaged"], "\n".join(v["lines"])))
        f.write("\n## Engagement lines per arm (round 0 and 1)\n")
        for x in arms:
            for rnd in (0, 1):
                lp = out / "bench" / ("srv_%s_r%d.log" % (x["name"], rnd))
                if lp.is_file():
                    ls = []
                    for l in open(lp, encoding="utf-8", errors="replace"):
                        if ENG.search(l) and "print_timing" not in l:
                            k = re.sub(r"^[\d.]+ ", "", l.rstrip())[:300]
                            if k not in ls:
                                ls.append(k)
                    f.write("\n### %s r%d\n```\n%s\n```\n" % (x["name"], rnd, "\n".join(ls[:40]) or "(none)"))
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--bench-budget-min", type=float, default=95)
    ap.add_argument("--mode", default="kv", choices=["kv", "spill16", "cache16"])
    a = ap.parse_args()
    work = Path(a.work); out = work / "out"; out.mkdir(parents=True, exist_ok=True)
    dl = work / "dl"; dl.mkdir(exist_ok=True)
    meta = {"dropped": []}
    free = shutil.disk_usage(str(work)).free
    log("disk free at", work, round(free / 2**30, 1), "GiB")
    need = sum(s for _, s, _ in GGUF) + 2 * 2**30 + 1500 * 2**20
    if free < need + 5 * 2**30:
        log("FATAL: not enough disk", free, "need", need); return 2
    env = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        env.pop(k, None)
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(fetch, HFB + n, dl / n, h): n for n, _, h in GGUF}
        futs.update({ex.submit(fetch, u, dl / (k + ".zip"), h): k for k, (u, h) in ZIPS.items()
                     if a.mode == "kv" or k == "unsloth"})
        res = {futs[f]: f.result() for f in cf.as_completed(futs)}
    meta["downloads"] = res
    log("downloads", json.dumps(res))
    for n, _, _ in GGUF:
        if not res[n]["ok"]:
            log("FATAL: model download failed", n); json.dump(meta, open(out / "meta.json", "w", encoding="utf-8"), indent=1); return 2
    bins = {}
    for k in ZIPS:
        if a.mode != "kv" and k != "unsloth":
            continue
        if not res[k]["ok"]:
            meta["dropped"].append("%s: zip download failed" % k); continue
        d = work / ("bin_" + k)
        with zipfile.ZipFile(dl / (k + ".zip")) as z:
            z.extractall(d)
        srv = next((Path(dp) / ("llama-server" + EXE) for dp, _, fs in os.walk(d) if "llama-server" + EXE in fs), None)
        if srv is None:
            meta["dropped"].append("%s: no llama-server in zip" % k); continue
        e = dict(env); e["PATH"] = str(srv.parent) + os.pathsep + e.get("PATH", "")
        rc1, ver = tool([srv, "--version"], e)
        rc2, devs = tool([srv, "--list-devices"], e)
        rc3, hlp = tool([srv, "--help"], e)
        (out / ("version_%s.txt" % k)).write_text(ver, encoding="utf-8")
        (out / ("devices_%s.txt" % k)).write_text(devs, encoding="utf-8")
        (out / ("help_%s.txt" % k)).write_text(hlp, encoding="utf-8")
        devl = [l.strip() for l in devs.splitlines() if re.search(r"^\s*(ROCm|HIP|Vulkan|CUDA)\d+:", l)]
        meta["dev_" + k] = " / ".join(devl) or ("NONE (rc %s): %s" % (rc2, devs.strip()[-300:].replace("\n", " | ")))
        log(k, "version rc", rc1, ver.strip()[-200:].replace("\n", " | "))
        log(k, "devices:", meta["dev_" + k])
        if not any(l.startswith(("ROCm", "HIP")) for l in devl):
            meta["dropped"].append("%s: --list-devices shows no ROCm/HIP GPU" % k); continue
        bins[k] = (srv, e, hlp)
    if "unsloth" not in bins:
        log("FATAL: unsloth asset unusable"); json.dump(meta, open(out / "meta.json", "w", encoding="utf-8"), indent=1); return 3
    model = str(dl / GGUF[0][0])
    if a.mode == "spill16":
        return spill16(a, out, meta, bins, model, env)
    if a.mode == "cache16":
        return cache16(a, out, meta, bins, model, env)
    menv = {"LLAMA_MOE_CACHE_MATERIALIZE": "0"}
    nokv = drop_groups(BASE, {"--cache-type-k", "--cache-type-v"})
    q8m0 = drop_groups(BASE, {f for f in flags_of(BASE) if f.startswith("--spec-")})
    f16m0 = drop_groups(nokv, {f for f in flags_of(BASE) if f.startswith("--spec-")})
    us = str(bins["unsloth"][0])
    arms = [{"name": "Q8", "argv": [us, "-m", model] + BASE, "env": menv, "depths_r0_extra": True},
            {"name": "F16", "argv": [us, "-m", model] + nokv, "env": menv, "depths_r0_extra": True},
            {"name": "Q8b", "argv": [us, "-m", model] + BASE, "env": menv},
            {"name": "Q8m0", "argv": [us, "-m", model] + q8m0, "env": menv},
            {"name": "F16m0", "argv": [us, "-m", model] + f16m0, "env": menv}]
    if "upstream" in bins:
        srv, e, hlp = bins["upstream"]
        unknown = {f for f in flags_of(nokv) if not re.search(r"(^|[\s,])%s([\s,=]|$)" % re.escape(f), hlp, re.M)}
        if "draft-mtp" not in hlp:
            unknown |= {f for f in flags_of(nokv) if f.startswith("--spec-")}
        upv = drop_groups(nokv, unknown)
        if unknown:
            meta["dropped"].append("UP: flags absent from upstream --help removed: %s" % sorted(unknown))
        arms.append({"name": "UP", "argv": [str(srv), "-m", model] + upv, "env": dict(menv, PATH=e["PATH"])})
    else:
        meta["dropped"].append("UP arm not run (see above)")
    for x in arms[:5]:
        x["env"] = dict(x["env"], PATH=bins["unsloth"][1]["PATH"])
    meta["arms"] = [dict(x) for x in arms]
    meta["arms_print"] = [{"name": x["name"], "argv": x["argv"]} for x in arms]
    plan = {"rounds": 2, "depths": [8192, 65536], "gen": 256, "budget_min": a.bench_budget_min,
            "optional_depths": [98304], "optional_cutoff_min": a.bench_budget_min * 0.45, "arms": []}
    for x in arms:
        p = {"name": x["name"], "argv": x["argv"], "env": x["env"]}
        plan["arms"].append(p)
    # round 0 adds 98304 for the two core arms (Q8, F16) only, while time allows (optional cutoff).
    plan["depths_by_round"] = {"0": [8192, 65536]}
    for p, x in zip(plan["arms"], arms):
        if x.get("depths_r0_extra"):
            p["depths_r0"] = [8192, 65536, 98304]
    json.dump(plan, open(out / "plan.json", "w", encoding="utf-8"), indent=1)
    json.dump(meta, open(out / "meta.json", "w", encoding="utf-8"), indent=1, default=str)
    log("plan:", [x["name"] for x in arms], "dropped:", meta["dropped"])
    r = subprocess.run([sys.executable, "-u", str(HERE / "bench_depth.py"), str(out / "plan.json"), str(out / "bench")], env=env)
    log("bench rc", r.returncode)
    for x in meta["arms"]:
        x.pop("env", None)
    summarize(out, meta)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
