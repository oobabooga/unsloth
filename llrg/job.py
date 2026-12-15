#!/usr/bin/env python3
"""On-box executor for llama_regress Tier 1 / Tier 2 (runs on a Kaggle / Colab / AMD CI / Vast box).

Input: plan.json next to this file (written by gpu/submit.py): payload files to fetch from a
private HF dataset, and a list of phases of steps. Steps in one phase run in parallel when they
use different GPUs (correctness: base on GPU 0, head on GPU 1 of a Kaggle T4x2); perf phases
list base / head steps alternated ABAB on one GPU and run strictly in order.

Every step's raw log is kept (gzipped, capped) and parsed into small JSON here, so the 5 MB
artifact limit is never the bottleneck; the verdict is computed locally (gpu/verdict.py).
Stdlib + huggingface_hub only.
"""
from __future__ import annotations

import concurrent.futures as cf
import glob
import gzip
import json
import os
import re
import shutil
import signal
import site
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

J = Path(__file__).resolve().parent
OUT = Path(os.environ.get("LLRG_OUT") or J / "out")
PLAN = Path(os.environ.get("LLRG_PLAN") or J / "plan.json")
WORK = Path(os.environ.get("LLRG_WORK", "/tmp/llrg"))
ANSI = re.compile(r"\x1b\[[0-9;]*m")
T0 = time.time()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:5.0f}s] {msg}"
    print(line, flush=True)
    with open(OUT / "summary.txt", "a") as f:
        f.write(line + "\n")


def sh(cmd, timeout=600, env=None, cwd=None):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                         start_new_session=True, text=True, errors="replace")
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out, False
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return -9, (out or "") + f"\n[llrg] TIMEOUT after {timeout}s\n", True


# ----------------------------------------------------------------------------- setup
def hf_get(repo, path, dest: Path):
    if dest.exists():
        return dest
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo, path, repo_type="dataset", local_dir=str(WORK / "dl"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(p, dest)
    return dest


def fetch(item, dest: Path):
    if item.get("hf"):
        repo, path = item["hf"].split(":", 1)
        return hf_get(repo, path, dest)
    if item.get("local"):
        return Path(os.path.expandvars(item["local"]))
    if item.get("url"):
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            urllib.request.urlretrieve(item["url"], tmp)
            tmp.replace(dest)
        if item.get("sha256"):     # public release assets: pinned digest, checked before anything runs
            import hashlib
            h = hashlib.sha256()
            with open(dest, "rb") as f:
                for b in iter(lambda: f.read(1 << 22), b""):
                    h.update(b)
            if h.hexdigest() != item["sha256"]:
                dest.unlink()
                raise SystemExit(f"sha256 mismatch for {item['url']}: got {h.hexdigest()} want {item['sha256']}")
        return dest
    raise SystemExit(f"bad payload item {item}")


def unpack(tb: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tb) as t:
        try:
            t.extractall(dest, filter="data")
        except TypeError:
            t.extractall(dest)


def cuda_libs(bundle_dirs):
    """Add NVIDIA's CUDA 13 runtime + cuBLAS wheels when the bundle's libggml-cuda misses them."""
    base = "/usr/lib64-nvidia:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib"
    for c in glob.glob("/usr/local/cuda-13*/targets/x86_64-linux/lib"):
        base += ":" + c
    need = set()
    for d in bundle_dirs:
        lib = Path(d) / "libggml-cuda.so"
        if lib.exists():
            rc, out, _ = sh(f"LD_LIBRARY_PATH={d}:{base} ldd {lib}", 60)
            need |= {l.split()[0] for l in out.splitlines() if "not found" in l}
    if any(".so.13" in n for n in need):
        sh(f'{sys.executable} -m pip install -q "nvidia-cublas>=13,<14" "nvidia-cuda-runtime>=13,<14"', 900)
    if any(".so.12" in n for n in need):
        sh(f'{sys.executable} -m pip install -q nvidia-cublas-cu12 nvidia-cuda-runtime-cu12', 900)
    ds = site.getsitepackages() + [site.getusersitepackages()]
    pl = sorted({os.path.dirname(p) for d in ds for p in glob.glob(d + "/nvidia/**/lib*.so*", recursive=True)})
    return ":".join([base] + pl), sorted(need)


# ----------------------------------------------------------------------------- parsers
def p_tbo(text, step):
    cases, totals = {}, []
    for line in ANSI.sub("", text).splitlines():
        m = re.match(r"^\s+([A-Z_0-9]+\(.*\)):\s+(OK|FAIL|not supported.*)$", line)
        if m:
            st = m.group(2)
            cases[m.group(1)] = "OK" if st == "OK" else ("FAIL" if st == "FAIL" else "NS")
        m = re.match(r"^\s+(\d+)/(\d+) tests passed", line)
        if m:
            totals.append([int(m.group(1)), int(m.group(2))])
    fails = sorted(k for k, v in cases.items() if v == "FAIL")
    return {"n_ok": sum(v == "OK" for v in cases.values()), "n_fail": len(fails), "n_ns": sum(v == "NS" for v in cases.values()),
            "fails": fails[:400], "ok_keys_sha": _sha(sorted(k for k, v in cases.items() if v == "OK")), "totals": totals,
            "ok": sorted(k for k, v in cases.items() if v == "OK")[:4000]}


def p_tbo_perf(text, step):
    out = {}
    for line in ANSI.sub("", text).splitlines():
        m = re.match(r"^\s+([A-Z_0-9]+\(.*\)):\s+(\d+) runs\s+-\s+([\d.]+) us/run", line)
        if m:
            out[m.group(1)] = float(m.group(3))
    return {"us_per_run": out, "n": len(out)}


def p_archs(text, step):
    rows = {}
    for line in ANSI.sub("", text).splitlines():
        if not line.startswith("|") or "---" in line or "Model arch" in line:
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 4:
            continue
        arch, dev, cfg = cols[0], cols[1], cols[2]
        st = " ".join(cols[3:])
        status = "FAIL" if "FAIL" in st else ("OK" if "OK" in st else "SKIP")
        if dev == "Meta":
            continue
        kind = "CPU" if ("(CPU)" in dev or dev.upper().startswith("CPU")) else "GPU"
        rows[f"{arch}|{cfg}|{kind}"] = {"status": status, "raw": st[:120], "dev": dev}
    return {"rows": rows, "n_fail": sum(r["status"] == "FAIL" for r in rows.values()),
            "n_ok": sum(r["status"] == "OK" for r in rows.values())}


def p_ppl(text, step):
    t = ANSI.sub("", text)
    out = {}
    for key, rx in (("ppl", r"Final estimate: PPL = ([\d.]+)"), ("kld_mean", r"Mean\s+KLD:\s+([-\d.e+]+)"),
                    ("kld_max", r"Maximum KLD:\s+([-\d.e+]+)"), ("top1", r"Same top p:\s+([\d.]+)"),
                    ("rms_dp", r"RMS Δp\s*:\s+([\d.]+)")):
        m = re.search(rx, t)
        if m:
            out[key] = float(m.group(1))
    return out


def p_text(text, step):
    import hashlib
    body = text.split("[llrg-stdout-end]")[0]
    return {"sha": hashlib.sha256(body.encode()).hexdigest()[:16], "head": body[-400:]}


def p_engage(text, step):
    t = ANSI.sub("", text)
    out = {"patterns": {}}
    for name, rx in (step.get("patterns") or {}).items():
        hits = re.findall(rx, t, re.M)
        out["patterns"][name] = {"n": len(hits), "first": [h if isinstance(h, str) else " ".join(h) for h in hits[:6]]}
    out["errors"] = re.findall(r"(?m)^.*(?:error|failed|abort|CUDA error|illegal memory).*$", t)[:8]
    return out


def p_bench(text, step):
    try:
        j = json.loads(text[text.index("["): text.rindex("]") + 1])
    except ValueError:
        return {"rows": [], "error": text[-300:]}
    return {"rows": [{"n_prompt": r.get("n_prompt"), "n_gen": r.get("n_gen"), "avg_ts": r.get("avg_ts"),
                      "stddev_ts": r.get("stddev_ts"), "samples_ts": r.get("samples_ts")} for r in j]}


PARSERS = {"tbo": p_tbo, "tbo_perf": p_tbo_perf, "archs": p_archs, "ppl": p_ppl, "text": p_text,
           "engage": p_engage, "bench": p_bench, "none": lambda t, s: {}}


def _sha(x):
    import hashlib
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- server step
def run_server(step, env):
    """Start llama-server, wait ready, send requests, stop; record load/reserve times."""
    import urllib.error
    port = step.get("port", 18000 + step.get("gpu", 0))
    cmd = step["cmd"] + f" --port {port} --host 127.0.0.1"
    logf = OUT / "logs" / (re.sub(r'[^A-Za-z0-9._-]+', "_", step["id"]) + ".srv.log")
    logf.parent.mkdir(parents=True, exist_ok=True)
    fh = open(logf, "w")
    p = subprocess.Popen(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    ready = False
    res = {"requests": []}
    while time.time() - t0 < step.get("load_timeout", 240):
        if p.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    res["ready_s"] = round(time.time() - t0, 2) if ready else None
    if ready:
        for body in step.get("requests", []):
            t1 = time.time()
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=step.get("req_timeout", 120)) as r:
                    j = json.loads(r.read())
                res["requests"].append({"ok": True, "s": round(time.time() - t1, 3), "content": (j.get("content") or "")[:200],
                                        "timings": j.get("timings"), "n": j.get("tokens_predicted")})
            except Exception as e:  # noqa: BLE001
                res["requests"].append({"ok": False, "s": round(time.time() - t1, 3), "error": repr(e)[:200]})
    alive = p.poll() is None
    if alive:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
    fh.close()
    text = logf.read_text(errors="replace")
    res["crashed"] = not alive and ready
    res["raw_exit"] = p.returncode
    # we stop a healthy server ourselves: that is rc 0; dying on its own or never getting ready is not
    res["exit"] = 0 if (alive and ready) else (p.returncode if p.returncode not in (None, 0) else 1)
    m = re.findall(r"sched_reserve: reserve took ([\d.]+) ms", text)
    res["reserve_ms"] = [float(x) for x in m]
    res.update(p_engage(text, step))
    return res, text


# ----------------------------------------------------------------------------- main
def run_step(step, envs):
    env = dict(os.environ)
    env.update(envs.get(step.get("arm"), {}))
    env.update(step.get("env") or {})
    if os.environ.get("LLRG_DRY") == "1":
        env["CUDA_VISIBLE_DEVICES"] = ""          # local mechanics check: never touch a host GPU
        env["HIP_VISIBLE_DEVICES"] = env["ROCR_VISIBLE_DEVICES"] = ""
        env["VK_ICD_FILENAMES"] = env["VK_DRIVER_FILES"] = "/nonexistent/llrg_dry.json"   # Vulkan sees no device
    elif step.get("gpu") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(step["gpu"])
        env["HIP_VISIBLE_DEVICES"] = str(step["gpu"])
    t0 = time.time()
    if step.get("kind") == "server":
        parsed, text = run_server(step, env)
        rc, timed_out = parsed.get("exit"), False
    else:
        cmd = step["cmd"]
        cwd = WORK / f"cwd_{step.get('arm') or 'x'}_{step.get('gpu')}"   # per lane: tests write fixed scratch names
        cwd.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(cwd)     # test-llama-archs round-trips through $TMPDIR/test-llama-archs-<n>.gguf
        rc, text, timed_out = sh(cmd, step.get("timeout", 600), env=env, cwd=str(cwd))
        try:
            parsed = PARSERS[step.get("parser", "none")](text, step)
        except Exception as e:  # noqa: BLE001
            parsed = {"parse_error": repr(e)}
    dt = round(time.time() - t0, 2)
    raw = OUT / "logs" / (re.sub(r'[^A-Za-z0-9._-]+', "_", step["id"]) + ".log.gz")
    raw.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw, "wt") as f:
        f.write(text[-400_000:])
    return {"id": step["id"], "case": step.get("case"), "arm": step.get("arm"), "rc": rc, "timeout": timed_out,
            "seconds": dt, "parsed": parsed, "tail": ANSI.sub("", text)[-600:] if rc not in (0, None) else ""}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text())
    rc, smi, _ = sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv,noheader || "
                    "rocm-smi --showproductname || true", 60)
    log(f"start nproc={os.cpu_count()} gpus: {smi.strip()}")
    expect = plan.get("expect_gpu")
    if expect and expect not in smi and os.environ.get("LLRG_DRY") != "1":
        log(f"WRONG GPU (want {expect})")
        (OUT / "results.json").write_text(json.dumps({"void": f"wrong gpu: {smi.strip()}"}))
        return 3
    dry = os.environ.get("LLRG_DRY") == "1"
    if not dry:
        sh(f"{sys.executable} -m pip install -q -U 'huggingface_hub>=0.30' hf_xet", 600)
    # payload
    arm_dirs, envs = {}, {}
    for name, items in plan["payload"].items():
        d = WORK / name
        for it in items:
            f = fetch(it, WORK / "dl2" / name / it["file"])
            if it.get("unpack"):
                unpack(f, d / it.get("into", ""))
            else:
                (d / it.get("into", "")).mkdir(parents=True, exist_ok=True)
                shutil.copy(f, d / it.get("into", "") / it["file"])
        arm_dirs[name] = d
        log(f"payload {name}: {sum(1 for _ in d.rglob('*'))} files")
    bundles = [str(arm_dirs[a] / "bundle") for a in plan.get("arms", []) if (arm_dirs[a] / "bundle").exists()]
    libs, missing = cuda_libs(bundles) if plan.get("backend", "cuda") == "cuda" and not dry else ("", [])
    log(f"cuda libs: missing before pip {missing}")
    for a in plan.get("arms", []):
        b = arm_dirs[a] / "bundle"
        envs[a] = {"LD_LIBRARY_PATH": f"{b}:{libs}", "BUNDLE": str(b), "GRAFT": str(arm_dirs[a] / "graft"), "WORKDIR": str(WORK),
                   "MODELS": str(arm_dirs.get("models", WORK / "models")), "ARM": a}
        rc, out, _ = sh(f"{b}/llama-server --version", 60, env=dict(os.environ, **envs[a]))
        log(f"arm {a}: {out.strip().splitlines()[0] if out.strip() else 'no version'} rc={rc}")
    # perf models
    for key, m in (plan.get("perf_models") or {}).items():
        dest = WORK / "perf" / key
        if not list(dest.glob("*.gguf")):
            from huggingface_hub import snapshot_download
            t1 = time.time()
            snapshot_download(m["repo"], allow_patterns=[m["include"]], local_dir=str(dest))
            log(f"perf model {key}: {[p.name for p in dest.rglob('*.gguf')]} in {time.time() - t1:.0f}s")
    # phases: every finished step is checkpointed, so a box killed mid-phase still returns its results;
    # a step never starts past the budget and its timeout is clipped to what is left
    import threading
    results, lock = [], threading.Lock()
    deadline = T0 + plan.get("budget_min", 40) * 60

    def checkpoint():
        (OUT / "results.json").write_text(json.dumps({"plan": plan.get("meta"), "gpus": smi.strip(), "results": results,
                                                      "partial": True}))

    def do(step):
        left = deadline - time.time()
        if left < 30:
            r = {"id": step["id"], "case": step.get("case"), "arm": step.get("arm"), "skipped": "budget"}
        else:
            step = dict(step, timeout=int(min(step.get("timeout", 600), left)))
            r = run_step(step, envs)
            log(f"  {r['id']}: rc={r.get('rc')} {r.get('seconds')}s" + (" TIMEOUT" if r.get("timeout") else ""))
        with lock:
            results.append(r)
            checkpoint()
        return r

    for ph in plan["phases"]:
        t1 = time.time()
        if ph.get("parallel"):
            lanes = {}
            for s in ph["steps"]:
                lanes.setdefault(s.get("gpu"), []).append(s)
            with cf.ThreadPoolExecutor(len(lanes) or 1) as ex:
                out = [f.result() for f in [ex.submit(lambda ss: [do(x) for x in ss], ss) for ss in lanes.values()]]
            done = [r for lane in out for r in lane]
        else:
            done = [do(s) for s in ph["steps"]]
        bad = [r["id"] for r in done if r.get("rc") not in (0, None) or r.get("timeout")]
        log(f"phase {ph['name']}: {len(ph['steps'])} steps in {time.time() - t1:.0f}s; nonzero rc: {bad[:6]}")
    (OUT / "results.json").write_text(json.dumps({"plan": plan.get("meta"), "gpus": smi.strip(), "results": results,
                                                  "seconds": round(time.time() - T0)}))
    log(f"done in {time.time() - T0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
