"""sd.cpp CPU thread default: Studio main (base) vs main + head.diff (head), Studio's own CPU image route
(router -> sd.cpp engine -> sd-server), GPU hidden. Linux and Windows.

Phase 1 (every OS): per model, base and head workers resident, one untimed first render each, then ABBA rounds,
a new prompt + seed per round shared by both arms.
Phase 2 (Linux, --sweep): the same route under a taskset of N whole cores (2N logical CPUs), arms
UNSLOTH_CPU_THREADS=N vs 2N, to place the core count where SMT siblings stop paying.
Outputs under art/: results.jsonl, worker logs, pngs, summary.json.
"""
import argparse, hashlib, json, os, re, shutil, statistics, subprocess, sys, time
from pathlib import Path

WORK = Path.cwd()
ART = WORK / "art"
ART.mkdir(exist_ok = True)
OUT = ART / "png"
OUT.mkdir(exist_ok = True)
T0 = time.time()
WIN = sys.platform == "win32"

ap = argparse.ArgumentParser()
ap.add_argument("--base-sha", required = True)
ap.add_argument("--rounds", type = int, default = 2)  # ABBA rounds: 2 timed renders per arm per round
ap.add_argument("--sweep", default = "")  # e.g. "8,4": whole-core tasksets for phase 2 (Linux)
ap.add_argument("--sweep-rounds", type = int, default = 1)
ap.add_argument("--models", default = "flux3_klein,zimage_turbo")
ap.add_argument("--sweep-models", default = "flux3_klein")
ap.add_argument("--size", type = int, default = 512)
ap.add_argument("--budget-min", type = float, default = 130)
A = ap.parse_args()

MODELS = {
    "flux3_klein": dict(repo = "unsloth/flux-3-image-klein-GGUF", gguf = "flux-3-image-klein-Q6_K.gguf", steps = 16, guidance = 1.0),
    "zimage_turbo": dict(repo = "unsloth/Z-Image-Turbo-GGUF", gguf = "z-image-turbo-Q6_K.gguf", steps = 8, guidance = 0.0),
}
PROMPTS = [
    "a photo of a red fox sitting in fresh snow, golden hour, detailed fur",
    "a cozy reading nook with a cat sleeping on a pile of books, warm afternoon sunlight",
    "a neon-lit street market at night in the rain, reflections on wet pavement",
    "a steampunk pocket watch with exposed brass gears on a velvet cloth, macro photo",
    "an alpine lake at dawn with mist over the water and pine trees, landscape photo",
    "a lighthouse on a rocky cliff during a storm, dramatic waves, oil painting",
    "a bowl of ramen with a soft boiled egg, steam rising, food photography",
    "an old library with tall wooden shelves and a rolling ladder, soft light",
]
SEED0 = 20261208
PAT = {
    "te": r"get_learned_condition completed, taking ([\d.]+)s",
    "denoise": r"sampling completed, taking ([\d.]+)s",
    "vae": r"decode_first_stage completed, taking ([\d.]+)s",
}
HIDE = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1",
        "GGML_VK_VISIBLE_DEVICES": ""}
RES = ART / "results.jsonl"


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush = True)


def record(obj):
    with open(RES, "a") as fh:
        fh.write(json.dumps(obj, default = str) + "\n")
    log("RESULT", json.dumps(obj, default = str)[:400])


def sh(cmd, logf = None, check = True, cwd = None):
    with open(logf or os.devnull, "a") as fh:
        p = subprocess.run(cmd, shell = True, stdout = fh if logf else subprocess.PIPE, stderr = subprocess.STDOUT,
                           cwd = cwd, text = True)
    if check and p.returncode != 0:
        tail = open(logf).read()[-3000:] if logf else (p.stdout or "")[-3000:]
        raise RuntimeError(f"rc={p.returncode}: {cmd}\n{tail}")
    return "" if logf else p.stdout


UV = shutil.which("uv") or str(Path(sys.executable).parent / ("uv.exe" if WIN else "uv"))


def host_info():
    info = {"platform": sys.platform, "cpu_count": os.cpu_count()}
    try:
        import psutil
        info.update(physical = psutil.cpu_count(logical = False), logical = psutil.cpu_count(logical = True),
                    mem_gb = round(psutil.virtual_memory().total / 2**30, 1))
    except Exception as e:  # noqa: BLE001
        info["psutil"] = str(e)
    if not WIN:
        info["affinity"] = len(os.sched_getaffinity(0))
        try:
            info["cpu.max"] = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
        except OSError:
            pass
        info["model"] = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                              if l.startswith("model name")), None)
    else:
        info["model"] = os.environ.get("PROCESSOR_IDENTIFIER")
    return info


def setup():
    lg = str(ART / "setup.log")
    trees = {}
    for name in ("base", "head"):
        d = WORK / f"src_{name}"
        sh(f"git init -q {d} && git -C {d} config core.autocrlf false && git -C {d} remote add origin https://github.com/unslothai/unsloth && "
           f"git -C {d} fetch -q --depth 1 origin {A.base_sha} && git -C {d} checkout -q FETCH_HEAD", logf = lg)
        if name == "head":
            # the head file itself (a checkout may have rewritten head.diff to CRLF); LF as in the repo
            dst = d / "studio" / "backend" / "core" / "inference" / "sd_cpp_backend.py"
            dst.write_bytes((WORK / "head_sd_cpp_backend.py").read_bytes().replace(b"\r\n", b"\n"))
        sh(f"git -C {d} diff --stat > {ART / f'tree_{name}.txt'}", check = False)
        trees[name] = str(d / "studio" / "backend")
    venv = WORK / "venv_studio"
    sh(f"{UV} venv -q --python 3.12 {venv}", logf = lg)
    py = str(venv / ("Scripts/python.exe" if WIN else "bin/python"))
    sh(f"{UV} pip install -q --python {py} \"torch<2.12\" torchvision --index-url https://download.pytorch.org/whl/cpu", logf = lg)
    v = sh(f"{py} -c \"import torch, torchvision;print(torch.__version__, torchvision.__version__)\"").split()
    con = WORK / "constraint.txt"
    con.write_text(f"torch=={v[0]}\ntorchvision=={v[1]}\n")
    req = WORK / "src_base" / "studio" / "backend" / "requirements"
    for rn, flags in (("no-torch-runtime.txt", ""), ("extras-no-deps.txt", "--no-deps"), ("studio.txt", ""),
                      ("diffusers-pin.txt", ""), ("diffusers-main.txt", "")):
        if (req / rn).exists() and (req / rn).read_text().strip():
            try:
                sh(f"{UV} pip install -q --python {py} -c {con} {flags} -r {req / rn} --index-url https://pypi.org/simple "
                   f"--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match", logf = lg)
            except Exception as e:  # noqa: BLE001
                log("req failed (continuing)", rn, str(e)[-600:])
    sh(f"{UV} pip install -q --python {py} psutil gguf numpy pillow", logf = lg, check = False)
    return py, trees


def studio_env(extra):
    env = dict(os.environ, UNSLOTH_STUDIO_HOME = str(WORK / "studio_home"), HF_HUB_DISABLE_TELEMETRY = "1",
               PYTHONUNBUFFERED = "1", **HIDE)
    env.pop("UNSLOTH_CPU_THREADS", None)
    env.update(extra or {})
    return env


def whole_cores(n):
    """CPU ids of the first n physical cores with all their SMT siblings (Linux)."""
    groups, seen = [], set()
    for cpu in sorted(os.sched_getaffinity(0)):
        if cpu in seen:
            continue
        sib = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        ids = set()
        for part in sib.split(","):
            a, _, b = part.partition("-")
            ids |= set(range(int(a), int(b or a) + 1))
        seen |= ids
        groups.append(sorted(ids))
    pick = groups[:n]
    return sorted(c for g in pick for c in g)


class Worker:
    def __init__(self, py, backend, model, arm, env = None, cpus = None):
        self.arm, self.model = arm, model
        M = MODELS[model]
        cmd = [py, "-u", str(WORK / "studio_worker.py"), "--backend", backend, "--repo", M["repo"], "--gguf", M["gguf"]]
        if not WIN:
            cmd = ["nice", "-n", "10"] + (["taskset", "-c", ",".join(map(str, cpus))] if cpus else []) + cmd
        self.logp = ART / f"worker_{model}_{arm}.log"
        self.err = open(self.logp, "w")
        t = time.time()
        self.proc = subprocess.Popen(cmd, env = studio_env(env), stdin = subprocess.PIPE, stdout = subprocess.PIPE,
                                     stderr = self.err, text = True, bufsize = 1)
        self.ready = self._read("READY")
        self.ready["wall_to_ready_s"] = time.time() - t
        argv = self.ready.get("sd_argv") or []
        self.threads = None
        for i, a in enumerate(argv):
            if a in ("-t", "--threads") and i + 1 < len(argv):
                self.threads = argv[i + 1]
        record({"kind": "ready", "model": model, "arm": arm, "env": env, "cpus": len(cpus) if cpus else None,
                "sd_threads_arg": self.threads, "sd_argv": argv, "load_s": self.ready.get("load_s"),
                "engine": self.ready.get("engine_cls"), "device": self.ready.get("device")})

    def _read(self, tag):
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                self.err.flush()
                raise RuntimeError(f"worker {self.arm} died:\n" + self.logp.read_text(errors = "replace")[-4000:])
            if ln.startswith("FAILED "):
                raise RuntimeError(f"worker {self.arm} load failed: {ln[:3000]}")
            if ln.startswith(tag + " "):
                return json.loads(ln[len(tag) + 1:])

    def render(self, phase, rep, kind):
        M = MODELS[self.model]
        out = OUT / f"{phase}_{self.model}_{self.arm}_r{rep}.png"
        self.err.flush()
        n0 = self.logp.stat().st_size
        req = {"prompt": PROMPTS[rep % len(PROMPTS)], "seed": SEED0 + rep, "steps": M["steps"], "guidance": M["guidance"],
               "width": A.size, "height": A.size, "out": str(out)}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        r = self._read("RESULT")
        self.err.flush()
        with open(self.logp, errors = "replace") as fh:
            fh.seek(n0)
            txt = fh.read()
        res = {"kind": kind, "phase": phase, "model": self.model, "arm": self.arm, "rep": rep, "seed": req["seed"],
               "s_img": r.get("wall"), "error": r.get("error"), "sd_threads_arg": self.threads,
               "sd_threads_peak": r.get("sd_threads_peak")}
        for k, pat in PAT.items():
            m = re.findall(pat, txt)
            if m:
                res[k] = float(m[-1])
        if out.exists():
            res["md5"] = hashlib.md5(out.read_bytes()).hexdigest()
            res["png"] = out.name
        record(res)
        return res

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(180)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def pixel_diff(a, b):
    try:
        import numpy as np
        from PIL import Image
        x = np.asarray(Image.open(a).convert("RGB"), dtype = np.int16)
        y = np.asarray(Image.open(b).convert("RGB"), dtype = np.int16)
        d = np.abs(x - y)
        return {"max_abs": int(d.max()), "mean_abs": float(d.mean())}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def abba(phase, model, wa, wb, rounds, rep0):
    """Untimed first render each, then `rounds` ABBA rounds. Returns timed rows."""
    rows = []
    wa.render(phase, rep0, "first")
    wb.render(phase, rep0, "first")
    rep = rep0 + 1
    for _ in range(rounds):
        for order in ((wa, wb), (wb, wa)):
            for w in order:
                rows.append(w.render(phase, rep, "timed"))
            for r in rows[-2:]:
                pass
            a_png = OUT / f"{phase}_{model}_{wa.arm}_r{rep}.png"
            b_png = OUT / f"{phase}_{model}_{wb.arm}_r{rep}.png"
            if a_png.exists() and b_png.exists():
                record({"kind": "pair", "phase": phase, "model": model, "rep": rep, "a": wa.arm, "b": wb.arm,
                        "same_md5": rows[-1].get("md5") == rows[-2].get("md5"), **pixel_diff(a_png, b_png)})
            rep += 1
            if time.time() - T0 > A.budget_min * 60:
                log("budget reached")
                return rows
    return rows


def summarize(rows):
    out = {}
    for r in rows:
        if r.get("kind") != "timed" or r.get("s_img") is None or r.get("error"):
            continue
        k = f"{r['phase']}|{r['model']}|{r['arm']}"
        out.setdefault(k, {"s_img": [], "denoise": [], "te": [], "vae": [], "threads": r.get("sd_threads_arg")})
        for f in ("s_img", "denoise", "te", "vae"):
            if r.get(f) is not None:
                out[k][f].append(r[f])
    for k, v in out.items():
        for f in ("s_img", "denoise", "te", "vae"):
            xs = v[f]
            v[f + "_median"] = statistics.median(xs) if xs else None
    return out


def main():
    record({"kind": "host", **host_info()})
    py, trees = setup()
    log("setup done", trees)
    rows = []
    rep = 0
    for model in [m for m in A.models.split(",") if m]:
        # prefetch: download the GGUFs + the sd.cpp binary once, outside any timed window
        M = MODELS[model]
        r = subprocess.run([py, "-u", str(WORK / "studio_worker.py"), "--backend", trees["base"], "--repo", M["repo"],
                            "--gguf", M["gguf"], "--prefetch"], env = studio_env({}), capture_output = True, text = True)
        (ART / f"prefetch_{model}.log").write_text((r.stdout + r.stderr)[-30000:])
        log("prefetch", model, r.returncode)
        if r.returncode:
            record({"kind": "prefetch_failed", "model": model, "tail": (r.stdout + r.stderr)[-3000:]})
            continue
        try:
            wa = Worker(py, trees["base"], model, "base")
            wb = Worker(py, trees["head"], model, "head")
            rows += abba("p1", model, wa, wb, A.rounds, rep)
            wa.close()
            wb.close()
        except Exception as e:  # noqa: BLE001
            record({"kind": "phase_error", "phase": "p1", "model": model, "error": str(e)[-3000:]})
        rep += 2 + 2 * A.rounds
    if A.sweep and not WIN:
        for n in [int(x) for x in A.sweep.split(",") if x]:
            cpus = whole_cores(n)
            for model in [m for m in A.sweep_models.split(",") if m]:
                if time.time() - T0 > A.budget_min * 60:
                    break
                try:
                    lo, hi = n, len(cpus)
                    wa = Worker(py, trees["base"], model, f"c{n}_t{lo}", {"UNSLOTH_CPU_THREADS": str(lo)}, cpus)
                    wb = Worker(py, trees["base"], model, f"c{n}_t{hi}", {"UNSLOTH_CPU_THREADS": str(hi)}, cpus)
                    # what each tree picks by itself under this taskset
                    for tree in ("base", "head"):
                        q = subprocess.run((["taskset", "-c", ",".join(map(str, cpus))]) + [
                            py, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                            "from core.inference.sd_cpp_backend import _default_threads; print(_default_threads())",
                            trees[tree]], env = studio_env({}), capture_output = True, text = True)
                        record({"kind": "default_under_taskset", "cores": n, "cpus": len(cpus), "tree": tree,
                                "default_threads": q.stdout.strip()[-20:], "err": q.stderr[-500:]})
                    rows += abba(f"p2c{n}", model, wa, wb, A.sweep_rounds, rep)
                    wa.close()
                    wb.close()
                except Exception as e:  # noqa: BLE001
                    record({"kind": "phase_error", "phase": f"p2c{n}", "model": model, "error": str(e)[-3000:]})
                rep += 2 + 2 * A.sweep_rounds
    # the default each tree picks on the whole host
    for tree in ("base", "head"):
        q = subprocess.run([py, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                            "from core.inference.sd_cpp_backend import _default_threads; print(_default_threads())",
                            trees[tree]], env = studio_env({}), capture_output = True, text = True)
        record({"kind": "default_threads", "tree": tree, "value": q.stdout.strip()[-20:], "err": q.stderr[-500:]})
    s = summarize(rows)
    (ART / "summary.json").write_text(json.dumps(s, indent = 1))
    for k, v in s.items():
        log("SUMMARY", k, "threads", v["threads"], "s_img", v["s_img"], "median", v["s_img_median"],
            "denoise_med", v["denoise_median"])
    log("JOB DONE")


if __name__ == "__main__":
    main()
