#!/usr/bin/env python3
"""V2 no-regression check of the llama.cpp prebuilt on an AMD gfx1151 runner (Linux or Windows), one backend per job.

Arms: OLD (live release, public asset), NEW (round 6 build, shipped in this branch as split parts, sha256 checked), OLD2 (= OLD again,
A/A), and optional swap arms (NEW's binaries with libllama replaced: NEWL = the same source built elsewhere (build-env control),
N562 = NEW + pin #562). Per model:
  text: llama-completion greedy 128 tokens, md5 of stdout, every arm of the model
  bench: llama-bench pp8192 (-p 8192 -n 0) and tg128 at depth 0 and 16384 (-p 0 -n 128 -d 0,16384), -r 2, R rotated rounds
  spec: llama-server Studio template argv (4 slots, 131072 ctx, --fit on, -ub 1024, --kv-unified, --fit-target 1216) with the
        model's speculative mode, mtpbench prompts code1 / chat1 / reason1 (d0) + d16k, greedy, 256 tokens, 2 rotated rounds
Writes only under --work. No token is used (anonymous downloads, sha256 checked).
"""
import argparse, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, zipfile, concurrent.futures as cf
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = ("Explain, step by step, how a bicycle stays upright while moving, and then list three common misconceptions "
          "about it with a short correction for each.")
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{int(time.time() - T0)}s]", *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, want):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    for _ in range(3):
        r = subprocess.run(["curl", "-fL", "--retry", "8", "--retry-delay", "10", "-sS", "-o", str(dest), url],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            h = sha256(dest)
            if h == want:
                return {"file": dest.name, "ok": True, "secs": round(time.time() - t), "sha256": h}
            log("SHA_BAD", dest.name, h, "want", want)
        else:
            log("DL_FAIL", dest.name, r.returncode, r.stderr[-300:])
    return {"file": dest.name, "ok": False, "secs": round(time.time() - t)}


def join_parts(parts, dest, want):
    with open(dest, "wb") as o:
        for p in parts:
            with open(HERE.parent / p, "rb") as f:
                shutil.copyfileobj(f, o, 1 << 24)
    h = sha256(dest)
    return {"file": Path(dest).name, "ok": h == want, "sha256": h, "secs": 0}


def extract(arc, dest):
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    if str(arc).endswith(".zip"):
        with zipfile.ZipFile(arc) as z:
            z.extractall(dest)
    else:
        subprocess.run(["tar", "xzf", str(arc), "-C", str(dest)], check=True)
    os.remove(arc)


def find_exe(root, name):
    for dp, _, fs in os.walk(root):
        if name + EXE in fs:
            return Path(dp) / (name + EXE)
    return None


def env_for(bindir, extra=None):
    e = dict(os.environ)
    e.update(extra or {})
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        e.pop(k, None)
    if WIN:
        e["PATH"] = str(bindir) + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = str(bindir)
    return e


def run(cmd, env, timeout, out_txt=None, err_txt=None):
    t = time.time()
    try:
        r = subprocess.run([str(c) for c in cmd], env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
        rc, so, se = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = "timeout", e.stdout or b"", e.stderr or b""
    if out_txt:
        Path(out_txt).write_bytes(so)
    se_t = se.decode("utf-8", "replace")
    if err_txt:
        Path(err_txt).write_text(se_t, encoding="utf-8")
    return rc, so, se_t, round(time.time() - t, 1)


def placement(stderr):
    keep = []
    for ln in stderr.splitlines():
        if re.search(r"offloaded \d+/\d+ layers|model buffer size|using device|ggml_vulkan: \d|ROCm devices|found \d+ ROCm|"
                     r"Device \d+:|load time|error|failed", ln, re.I):
            keep.append(ln.strip()[:200])
    return keep[:30]


def med(x):
    x = [v for v in x if v is not None]
    return statistics.median(x) if x else None


def append(rows, rows_f, r):
    rows.append(r)
    with open(rows_f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(r) + "\n")


TESTS = ("pp512", "pp8192", "tg128@d0", "tg128@d16384")


def gpu_clock_state():
    """Linux amdgpu: power_dpm_force_performance_level and the current sclk/mclk per card (timing is VOID when a level is low)."""
    import glob
    res = []
    for c in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        d = os.path.join(c, "device")
        try:
            lvl = open(os.path.join(d, "power_dpm_force_performance_level")).read().strip()
        except OSError:
            continue
        cur = {}
        for k in ("pp_dpm_sclk", "pp_dpm_mclk"):
            try:
                cur[k] = " ".join(l.strip() for l in open(os.path.join(d, k)) if "*" in l)
            except OSError:
                cur[k] = "?"
        res.append({"card": os.path.basename(c), "bus": os.path.basename(os.path.realpath(d)), "level": lvl, **cur})
    for f in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            res.append({"card": "host", "cgroup_cpu": open(f).read().strip(), "nproc": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None})
            break
        except OSError:
            pass
    return res


CLOCKS = []


def summarize(rows, spec_res, cfg, backend, out):
    L = [f"# AMD gfx1151 ({'Windows' if WIN else 'Linux'}) {backend}: OLD {cfg['old_tag']} vs NEW {cfg['new_tag']} "
         f"(OLD2 = OLD again, A/A; NEWL = NEW source, libllama built off-runner; N562 = NEW + #562 libllama)", ""]
    if CLOCKS:
        host = [c for c in CLOCKS if c["card"] == "host"]
        cards = [c for c in CLOCKS if c["card"] != "host"]
        low = [c for c in cards if c["level"] == "low"]
        L += ["GPU clocks at start: " + "; ".join(f"{c['card']} {c['bus']} level={c['level']} sclk[{c['pp_dpm_sclk']}] mclk[{c['pp_dpm_mclk']}]" for c in cards), ""]
        for h in host:
            L += [f"Host CPU at start: cgroup cpu {h['cgroup_cpu']}, nproc {h['nproc']}, affinity {h['affinity']}", ""]
            q = h["cgroup_cpu"].split()
            if q and q[0] not in ("max", "-1") and len(q) == 2 and int(q[0]) / int(q[1]) < 2:
                L += [f"**TIMING HOST-LIMITED: cgroup CPU quota {int(q[0]) / int(q[1]):.2f} cores**", ""]
        if low:
            L += [f"**TIMING VOID if the run used {', '.join(c['card'] + ' ' + c['bus'] for c in low)}: power_dpm_force_performance_level=low**", ""]
    L += [
         "## Text (greedy 128 tokens, md5 of stdout)", "", "| model | arm | md5 | vs OLD | rc | load s |", "|---|---|---|---|---|---|"]
    js = {"text": [], "bench": [], "spec": spec_res}
    models = list(dict.fromkeys(r["model"] for r in rows))
    for m in models:
        tx = {r["arm"]: r for r in rows if r["kind"] == "text" and r["model"] == m}
        o = tx.get("OLD", next(iter(tx.values()), {})).get("md5")
        for a, r in tx.items():
            same = "SAME" if r["md5"] == o and r["rc"] == 0 else ("DIFF" if r["rc"] == 0 else "FAIL")
            L.append(f"| {m} | {a} | {r['md5'][:10]} | {same} | {r['rc']} | {r['secs']} |")
            js["text"].append({"model": m, "arm": a, "md5": r["md5"], "vs_old": same, "rc": r["rc"]})
    L += ["", "## llama-bench (tok/s; median of rounds; A/A band = (max-min)/median of OLD+OLD2 samples)", "",
          "| model | test | OLD | OLD2 | A/A band % | arm | arm med [samples] | vs OLD+OLD2 mean % | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        arms = list(dict.fromkeys(r["arm"] for r in rows if r["kind"] == "bench" and r["model"] == m))
        if not arms:
            continue
        for t in TESTS:
            s = {a: [r[t] for r in rows if r["kind"] == "bench" and r["model"] == m and r["arm"] == a and r.get(t)] for a in arms}
            refs = ("OLDS", "OLDS2") if "OLDS" in arms else (("OLD", "OLD2") if "OLD" in arms else (arms[0],))
            base = sum((s.get(x, []) for x in refs), [])
            if not base:
                continue
            bm = med(base); band = 100 * (max(base) - min(base)) / bm; bmean = statistics.mean(base)
            for a in arms:
                if a in refs or not s[a]:
                    continue
                n = med(s[a]); d = 100 * (n / bmean - 1)
                v = "SLOWER" if n < min(base) and d < -1.0 else "ok"
                L.append(f"| {m} | {t} | {med(s.get(refs[0], [])) or 0:.2f} | {med(s.get('OLD2', [])) or 0:.2f} | {band:.2f} | {a} | {n:.2f} "
                         f"[{'/'.join(f'{x:.1f}' for x in s[a])}] | {d:+.2f} | {v} |")
                js["bench"].append({"model": m, "test": t, "arm": a, "samples": s, "aa_band_pct": band, "delta_pct": d, "verdict": v})
    if spec_res:
        L += ["", "## Speculative (llama-server Studio template, greedy, 256 tokens)", "",
              "| model | mode | arm | d0 tok/s [rounds] | d16K tok/s [rounds] | TTFT 16K s | mean len d0 / 16K | text sha == OLD | fails | VRAM peak / delta MiB |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for key, d in spec_res.items():
            m, mode = key.rsplit("|", 1)
            for a, v in d["summ"].items():
                if "d0" not in v:
                    continue
                f = lambda x, k=1: ("%.*f" % (k, x)) if isinstance(x, (int, float)) else "-"  # noqa: E731
                L.append(f"| {m} | {mode} | {a} | {f(v['d0'])} {v['d0_all']} | {f(v['d16k'])} {v['d16k_all']} | {f(v['ttft16k'], 2)} | "
                         f"{f(v['mean_len0'], 2)} / {f(v['mean_len16k'], 2)} | {d['same'].get(a, '-')} | {v.get('fail', '-')} | {v.get('vram_peak_mib', '-')} / {v.get('vram_delta_mib', '-')} |")
    Path(out, "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    Path(out, "summary.json").write_text(json.dumps(js, indent=1), encoding="utf-8")


def vram_used():
    tot = 0
    for p in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"):
        try:
            tot += int(p.read_text())
        except Exception:
            pass
    return tot


def fit_target_for(srv, budget_mib):
    """--fit-target that leaves budget_mib of the first device's free memory to llama.cpp (emulates a smaller card)."""
    rc, so, se, _ = run([srv, "--list-devices"], env_for(srv.parent), 120)
    txt = so.decode("utf-8", "replace") + se
    m = re.search(r"\((\d+) MiB, (\d+) MiB free\)", txt)
    free = int(m.group(2)) if m else 0
    t = max(1216, free - budget_mib)
    log("fit16: device free", free, "MiB -> --fit-target", t, "|", " ".join(l.strip() for l in txt.splitlines() if "MiB" in l)[:300])
    return t


def spec_cell(cfg_spec, model_path, files, arm_bins, out, rounds, ready_s, menv=None, mextra=(), arm_env=None):
    sys.path.insert(0, str(HERE))
    import mtpbench, threading  # noqa: E402
    if not getattr(mtpbench, "_v2_wrapped", False):
        orig = mtpbench.launch
        def launch(arm, out_, rnd, rows_f, fill):
            base0 = vram_used(); peak = [base0]; stop = threading.Event()
            def samp():
                while not stop.is_set():
                    peak[0] = max(peak[0], vram_used()); time.sleep(0.5)
            t = threading.Thread(target=samp, daemon=True); t.start()
            try:
                orig(arm, out_, rnd, rows_f, fill)
            finally:
                stop.set(); t.join(2)
                with open(os.path.join(out_, "vram.jsonl"), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"arm": arm["name"], "round": rnd, "base_mib": base0 >> 20, "peak_mib": peak[0] >> 20,
                                         "delta_mib": (peak[0] - base0) >> 20}) + "\n")
        mtpbench.launch = launch; mtpbench._v2_wrapped = True
    keep = cfg_spec.get("prompts", ["code1", "chat1", "reason1"])
    mtpbench.PROMPTS[:] = [p for p in mtpbench.ALLPROMPTS if p[0] in keep]
    mtpbench.N_D16K = cfg_spec.get("d16k_variants", 1)
    mtpbench.N_OUT = 256
    base = ["--host", "127.0.0.1", "--port", "18431", "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "131072",
            "--ubatch-size", "1024", "--fit", "on", "--metrics", "--kv-unified", "--fit-target", "1216", "--jinja", "--verbosity", "4"]
    if cfg_spec.get("reasoning"):
        base += ["--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": true}']
    def ph(x):
        if x == "{fit16}":
            return str(fit_target_for(next(iter(arm_bins.values())), cfg_spec.get("budget_mib", 16384)))
        return str(files.get(x[1:-1], x)) if x.startswith("{") else x
    args = [ph(x) for x in cfg_spec["args"]]
    arms = [{"name": a, "cmd": [str(srv), "-m", str(model_path)] + base + list(mextra) + args, "env": dict(menv or {}, **(arm_env or {}).get(a, {}), **({"LD_LIBRARY_PATH": str(srv.parent)} if not WIN else
             {"PATH": str(srv.parent) + os.pathsep + os.environ.get("PATH", "")})), "port": 18431, "sampling": "greedy", "ready_s": ready_s,
             "max_rounds": cfg_spec.get("arm_rounds", {}).get(a, 99)}
            for a, srv in arm_bins.items()]
    os.makedirs(out, exist_ok=True)
    json.dump({"rounds": rounds, "arms": arms}, open(os.path.join(out, "plan.json"), "w", encoding="utf-8"), indent=1)
    log("spec argv", " ".join(arms[0]["cmd"]))
    mtpbench.run(os.path.join(out, "plan.json"), os.path.join(out, "p"))
    res = mtpbench.summ(os.path.join(out, "p"))
    try:
        for l in open(os.path.join(out, "p", "vram.jsonl"), encoding="utf-8"):
            v = json.loads(l); r = res.setdefault(v["arm"], {}); r["vram_peak_mib"] = max(r.get("vram_peak_mib", 0), v["peak_mib"])
            r["vram_delta_mib"] = max(r.get("vram_delta_mib", 0), v["delta_mib"])
    except Exception:
        pass
    rows = [json.loads(l) for l in open(os.path.join(out, "p", "rows.jsonl"), encoding="utf-8") if l.strip()]
    sha = {}
    for r in rows:
        if r.get("status") == "ok":
            sha.setdefault(r["arm"], {})[(r["round"], r["prompt"])] = r.get("sha")
    same = {}
    ref = next(iter(arm_bins))
    if ref in sha:
        for a, k in sha.items():
            same[a] = f"{sum(sha[ref].get(x) == v for x, v in k.items())}/{len(k)}"
    return {"summ": res, "same": same}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--backend", required=True)
    ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--budget-min", type=float, default=280); ap.add_argument("--skip-spec", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if not WIN:
        CLOCKS[:] = gpu_clock_state()
        for c in CLOCKS:
            log("gpu clock", c)
    W = Path(a.work); O = W / "out"; O.mkdir(parents=True, exist_ok=True); M = W / "m"; B = W / "bins"
    rows_f = O / "rows.jsonl"; rows = []; spec_res = {}
    bk = cfg["backends"][a.backend]
    ex = cf.ThreadPoolExecutor(6)
    def get_model(f, dest):
        lp = f.get("local")
        mc = os.environ.get("V2_MODEL_CACHE")
        if not lp and mc and "/resolve/" in f["url"]:
            import glob
            repo = f["url"].split("huggingface.co/", 1)[1].split("/resolve/", 1)[0]
            hits = [h for h in glob.glob(os.path.join(mc, repo, "*", f["path"])) if os.path.getsize(h) == f["size"]]
            lp = hits[0] if hits else None
        if lp and os.path.isfile(lp) and os.path.getsize(lp) == f["size"]:
            dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                os.symlink(lp, dest)
            return {"file": dest.name, "ok": True, "local": lp, "sha256": "size-checked only"}
        return fetch(f["url"], dest, f["sha256"])
    by_dest = {}
    def sub(f, dest):
        if str(dest) not in by_dest:
            by_dest[str(dest)] = ex.submit(get_model, f, dest)
        return by_dest[str(dest)]
    mod_futs = {m["name"]: {f["key"]: sub(f, M / m.get("dir", m["name"]) / Path(f["path"]).name) for f in m["files"]}
                for m in cfg["models"]}
    bins = {}; dl = []
    for tk, ad in bk.items():
        arc = W / ad["name"]
        res = join_parts(ad["parts"], arc, ad["sha256"]) if "parts" in ad else fetch(ad["url"], arc, ad["sha256"])
        dl.append(res)
        if not res["ok"]:
            log("FATAL asset", ad["name"], res); continue
        d = B / tk; extract(arc, d)
        comp = find_exe(d, "llama-completion")
        if not comp:
            log("FATAL no llama-completion in", ad["name"]); continue
        bins[tk] = comp.parent
    for sw, sd in cfg.get("swaps", {}).get(a.backend, {}).items():
        if sd["base"] not in bins:
            continue
        d = B / sw
        shutil.copytree(bins[sd["base"]], d, symlinks=True)
        for dst, src in sd["files"].items():
            p = HERE.parent / src
            if sha256(p) != sd["sha256"][dst]:
                log("FATAL swap sha", sw, dst); break
            t = d / dst
            if t.is_symlink() or t.exists():
                t.unlink()
            if str(p).endswith(".xz"):
                import lzma
                with lzma.open(p) as fi, open(t, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
            else:
                shutil.copy(p, t)
            os.chmod(t, 0o755)
        else:
            bins[sw] = d
    bins["OLD2"] = bins.get("OLD")
    built = {}
    bj = W / "bins10.json"
    if bj.exists():
        bjd = json.loads(bj.read_text(encoding="utf-8"))
        benv = {}
        if bjd.get("_rocblas"):
            benv["ROCBLAS_TENSILE_LIBPATH"] = bjd["_rocblas"]
        if bjd.get("_hipblaslt"):
            benv["HIPBLASLT_TENSILE_LIBPATH"] = bjd["_hipblaslt"]
        for k, v in bjd.items():
            if not k.startswith("_"):
                bins[k] = Path(v); built[k] = benv
    for al, src in cfg.get("aliases", {}).items():
        if src in built:
            built[al] = built[src]
    ae = cfg.setdefault("arm_env", {})
    for k, benv in built.items():
        ae[k] = dict(benv, **ae.get(k, {}))
    log("arms:", {k: str(v) for k, v in bins.items()}, "arm_env:", ae)
    for al, src in cfg.get("aliases", {}).items():
        if bins.get(src):
            bins[al] = bins[src]
    for tk, d in bins.items():
        if d is None or tk == "OLD2":
            continue
        comp = d / ("llama-completion" + EXE); srv = d / ("llama-server" + EXE)
        info = []
        for c in ([comp, "--version"], [srv, "--list-devices"]):
            rc, so, se, _ = run(c, env_for(d), 120)
            info.append(f"$ {Path(c[0]).name} {c[1]} rc={rc}\n{so.decode('utf-8', 'replace')}{se[-1500:]}")
        Path(O, f"bin_{tk}.txt").write_text("\n".join(info), encoding="utf-8")
        log(f"bin {tk}:", " | ".join(x.strip().splitlines()[-1] if x.strip() else "" for x in info))
    for m in cfg["models"]:
        res = {k: f.result() for k, f in mod_futs[m["name"]].items()}
        dl += [r for r in res.values() if r not in dl]
        Path(O, "downloads.json").write_text(json.dumps(dl, indent=1), encoding="utf-8")
        if not all(r["ok"] for r in res.values()):
            log("model download failed", m["name"]); continue
        files = {k: M / m.get("dir", m["name"]) / Path(f["path"]).name for k, f in ((f["key"], f) for f in m["files"])}
        mp = files["main"]
        arms = [x for x in m["arms"] if bins.get(x)]
        if (time.time() - T0) / 60 > a.budget_min:
            log("BUDGET exhausted; skipping", m["name"]); continue
        for arm in (arms if m.get("prof") else []):
            # kernel trace of one llama-bench run (rocprofv3 --kernel-trace --stats), kernel_stats.csv per arm
            d = bins[arm]; bench = d / ("llama-bench" + EXE); pd = O / f"prof_{m['name'].replace('|', '_')}_{arm}"
            cmd = ["rocprofv3", "--kernel-trace", "--stats", "-d", pd, "-o", "run", "--output-format", "csv", "--",
                   bench, "-m", mp, "-ngl", "999", "-fa", "1", "-r", "1"] + list(m["prof"]) + m.get("extra", [])
            rc, so, se, secs = run(cmd, env_for(d, dict(m.get("env") or {}, **cfg.get("arm_env", {}).get(arm, {}))), 1800, O / f"prof_{m['name'].replace('|', '_')}_{arm}.txt", O / f"prof_{m['name'].replace('|', '_')}_{arm}.err")
            log("prof", m["name"], arm, "rc", rc, f"{secs}s")
        for arm in (arms if m.get("mem_ctx") else []):
            # compute buffer size at a long context (llama-completion --verbosity 4 prints it)
            d = bins[arm]; comp = d / ("llama-completion" + EXE)
            cmd = [comp, "-m", mp, "-ngl", "999", "-fa", "on", "-c", str(m["mem_ctx"]), "-n", "4", "--temp", "0", "--seed", "1",
                   "-no-cnv", "--no-display-prompt", "--verbosity", "4", "-p", "hi"] + m.get("extra", [])
            rc, so, se, secs = run(cmd, env_for(d, dict(m.get("env") or {}, **cfg.get("arm_env", {}).get(arm, {}))), 1800, O / f"mem_{m['name'].replace('|', '_')}_{arm}.txt", O / f"mem_{m['name'].replace('|', '_')}_{arm}.err")
            lines = [l.strip() for l in (se.decode("utf-8", "replace") if isinstance(se, bytes) else se).splitlines() if "compute buffer size" in l or "memory_breakdown_print: |   -" in l]
            log("mem", m["name"], arm, "rc", rc, " | ".join(l.split("I ", 1)[-1] for l in lines)[:400])
            with open(rows_f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"kind": "mem", "model": m["name"], "arm": arm, "rc": rc, "lines": lines}) + "\n")
        for arm in [x for x in m.get("text_arms", arms) if bins.get(x)]:
            d = bins[arm]; comp = d / ("llama-completion" + EXE)
            cmd = [comp, "-m", mp, "-ngl", "999", "-fa", "on", "-c", "4096", "-n", "128", "--temp", "0", "--seed", "1",
                   "-no-cnv", "--no-display-prompt", "-p", PROMPT] + m.get("extra", [])
            rc, so, se, secs = run(cmd, env_for(d, dict(m.get("env") or {}, **cfg.get("arm_env", {}).get(arm, {}))), 1800, O / f"text_{m['name'].replace('|', '_')}_{arm}.txt", O / f"text_{m['name'].replace('|', '_')}_{arm}.err")
            r = {"kind": "text", "model": m["name"], "arm": arm, "rc": rc, "secs": secs, "md5": hashlib.md5(so).hexdigest(),
                 "nbytes": len(so), "placement": placement(se), "head": so[:160].decode("utf-8", "replace")}
            log("text", m["name"], arm, "rc", rc, r["md5"], f"{secs}s")
            append(rows, rows_f, r)
        summarize(rows, spec_res, cfg, a.backend, O)
        if any("=CPU" in str(x) for x in m.get("extra", [])):
            # tensors kept on the CPU are read from the mmapped GGUF on every token: make sure the files are
            # in the page cache first, or a cold cache turns the bench into a disk benchmark
            t0 = time.time()
            for f in files.values():
                with open(f, "rb") as fh:
                    while fh.read(1 << 24):
                        pass
            log("preread", m["name"], f"{time.time() - t0:.0f}s")
        barms = [x for x in m.get("bench_arms", arms) if bins.get(x)]
        for ri in range(m.get("bench_rounds", a.rounds)):
            order = barms[ri % len(barms):] + barms[:ri % len(barms)] if barms else []
            for arm in order:
                if (time.time() - T0) / 60 > a.budget_min:
                    break
                d = bins[arm]; bench = d / ("llama-bench" + EXE)
                r = {"kind": "bench", "model": m["name"], "arm": arm, "round": ri}
                if hasattr(os, "getloadavg"):
                    r["load1"] = round(os.getloadavg()[0], 2); r["ncpu"] = os.cpu_count()
                for tag, extra in (("pp", ["-p", m.get("pp", "512,8192"), "-n", "0"]), ("tg", ["-p", "0", "-n", "128", "-d", m.get("tg_depths", "0,16384")]),
                                   ("pps", ["-p", m.get("pp_sizes", "4,16,64,256"), "-n", "0"])):
                    if tag not in m.get("bench_tags", ("pp", "tg")):
                        continue
                    cmd = [bench, "-m", mp, "-ngl", "999", "-fa", "1", "-r", "2", "-o", "json"] + extra + m.get("extra", [])
                    rc, so, se, secs = run(cmd, env_for(d, dict(m.get("env") or {}, **cfg.get("arm_env", {}).get(arm, {}))), 3000, O / f"bench_{m['name'].replace('|', '_')}_{tag}_r{ri}_{arm}.json",
                                           O / f"bench_{m['name'].replace('|', '_')}_{tag}_r{ri}_{arm}.err")
                    r[f"rc_{tag}"] = rc; r[f"secs_{tag}"] = secs
                    try:
                        for e in json.loads(so.decode("utf-8", "replace")):
                            k = f"pp{e['n_prompt']}" if e.get("n_gen", 0) == 0 else f"tg{e['n_gen']}@d{e.get('n_depth', 0)}"
                            r[k] = e["avg_ts"]; r[k + "_samples"] = e.get("samples_ts")
                            r.setdefault("build", e.get("build_commit")); r.setdefault("backends", e.get("backends"))
                    except Exception as exc:
                        r[f"parse_error_{tag}"] = str(exc)[:200]; r[f"stderr_{tag}"] = se[-800:]
                log("bench", m["name"], f"r{ri}", arm, {k: round(v, 2) for k, v in r.items() if k in TESTS or (k.startswith("pp") and isinstance(v, float))})
                append(rows, rows_f, r)
            summarize(rows, spec_res, cfg, a.backend, O)
        if not a.skip_spec:
            for sp in m.get("spec", []):
                if (time.time() - T0) / 60 > a.budget_min:
                    log("BUDGET exhausted; skipping spec", m["name"], sp["name"]); break
                sarms = {x: bins[x] / ("llama-server" + EXE) for x in sp.get("arms", arms) if bins.get(x)}
                try:
                    spec_res[f"{m['name']}|{sp['name']}"] = spec_cell(sp, mp, files, sarms, O / f"spec_{m['name'].replace('|', '_')}_{sp['name']}",
                                                                      sp.get("rounds", 2), 1800, m.get("env"), m.get("srv_extra", []),
                                                                      cfg.get("arm_env"))
                except Exception as exc:
                    log("spec cell failed", m["name"], sp["name"], exc)
                summarize(rows, spec_res, cfg, a.backend, O)
    summarize(rows, spec_res, cfg, a.backend, O)
    print(Path(O, "summary.md").read_text(encoding="utf-8"))
    nb = sum(1 for r in rows if r["kind"] == "bench" and any(isinstance(v, float) and (k.startswith("pp") or k.startswith("tg")) for k, v in r.items()))
    nt = sum(1 for r in rows if r["kind"] == "text" and r.get("rc") == 0)
    log("RUN DONE bench rows with data:", nb, "text rows ok:", nt)
    sys.exit(0 if (nb or nt) else 1)


if __name__ == "__main__":
    main()
