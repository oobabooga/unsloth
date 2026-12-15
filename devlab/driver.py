"""A/B the iGPU lookup-table estimate: main (A) vs PR (B), same install, same host.

Env: STUDIO_PY, LLAMA_DIR, REPO_A, REPO_B, DIST_A, DIST_B, WORK, OUT, PW_PY (optional),
MODEL_REPO, VARIANT, LABEL, TARGET_AVAIL_GIB, SCENARIOS (comma list of fits,pressure)."""
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

E = os.environ
OUT = E["OUT"]
WORK = E["WORK"]
os.makedirs(OUT, exist_ok = True)
MODEL = E.get("MODEL_REPO", "unsloth/Qwen4-35B-A3B-GGUF")
VARIANT = E.get("VARIANT", "UD-Q4_K_XL")
LABEL = E.get("LABEL", MODEL.split("/")[-1])
SIDES = {
    "main": {"repo": E["REPO_A"], "dist": E["DIST_A"], "port": 8811},
    "pr": {"repo": E["REPO_B"], "dist": E["DIST_B"], "port": 8812},
}
RESULTS = {"scenarios": {}}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush = True)


def save():
    with open(os.path.join(OUT, "results.json"), "w", encoding = "utf-8") as fh:
        json.dump(RESULTS, fh, indent = 2, default = str)


def side_env(name):
    env = dict(E)
    env["UNSLOTH_STUDIO_HOME"] = os.path.join(WORK, f"home-{name}")
    env["UNSLOTH_LLAMA_CPP_PATH"] = E["LLAMA_DIR"]
    env.update(LANG = "en_US.UTF-8", LANGUAGE = "en_US", LC_ALL = "en_US.UTF-8", PYTHONUTF8 = "1")
    return env


def start(name):
    s = SIDES[name]
    os.makedirs(side_env(name)["UNSLOTH_STUDIO_HOME"], exist_ok = True)
    s["log"] = os.path.join(OUT, f"server-{name}.log")
    fh = open(s["log"], "w", encoding = "utf-8")
    run_py = os.path.join(s["repo"], "studio", "backend", "run.py")
    s["proc"] = subprocess.Popen(
        [E["STUDIO_PY"], run_py, "--host", "127.0.0.1", "--port", str(s["port"]), "--frontend", s["dist"]],
        cwd = os.path.dirname(run_py),
        env = side_env(name),
        stdout = fh,
        stderr = subprocess.STDOUT,
    )


def http(name, method, path, body = None, token = None, timeout = 120):
    url = f"http://127.0.0.1:{SIDES[name]['port']}{path}"
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data = data, method = method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout = timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return r.status, (json.loads(raw) if raw.strip().startswith(("{", "[")) else raw)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def wait_health(name, limit = 900):
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            code, _ = http(name, "GET", "/api/health", timeout = 5)
            if code == 200:
                return True
        except Exception:
            pass
        if SIDES[name]["proc"].poll() is not None:
            return False
        time.sleep(3)
    return False


def auth(name):
    home = side_env(name)["UNSLOTH_STUDIO_HOME"]
    pw = open(os.path.join(home, "auth", ".bootstrap_password"), encoding = "utf-8").read().strip()
    _, r = http(name, "POST", "/api/auth/login", {"username": "unsloth", "password": pw})
    tok = r["access_token"]
    _, r = http(
        name,
        "POST",
        "/api/auth/change-password",
        {"current_password": pw, "new_password": "DevlabAB-" + str(int(time.time())) + "!x"},
        token = tok,
    )
    SIDES[name]["token"] = r.get("access_token") or tok


def api(name, method, path, body = None, timeout = 300):
    return http(name, method, path, body, token = SIDES[name]["token"], timeout = timeout)


def probe():
    code = (
        "import json\n"
        "from core.inference.llama_cpp import LlamaCppBackend as B\n"
        "b = B._find_llama_server_binary()\n"
        "print(json.dumps({'binary': b, 'vulkan': B._is_vulkan_backend(b),"
        " 'gpu_rows': B._get_gpu_memory(b, for_llama_server = True),"
        " 'avail_mib': B._available_system_memory_mib(), 'total_mib': B._total_system_memory_mib()}))\n"
    )
    backend = os.path.join(SIDES["pr"]["repo"], "studio", "backend")
    r = subprocess.run(
        [E["STUDIO_PY"], "-c", code], cwd = backend, env = side_env("probe"),
        capture_output = True, text = True, timeout = 300,
    )
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    return json.loads(line[-1]) if line else {"stdout": r.stdout[-3000:], "stderr": r.stderr[-3000:]}


ESTIMATES = {
    "default": {},
    "dio": {"load_mode": "dio"},
    "manual20": {"gpu_memory_mode": "manual", "gpu_layers": 20},
}
BASE = {"model_path": MODEL, "gguf_variant": VARIANT, "n_ctx": 32768, "cache_type_kv": "q8_0"}
KEYS = ("weights_bytes", "lookup_table_bytes", "lookup_table_on_disk", "kv_bytes", "gpu_bytes", "total_bytes")


def estimate(name, extra):
    code, r = api(name, "POST", "/api/inference/estimate-memory", {**BASE, **extra}, timeout = 600)
    if code != 200 or not isinstance(r, dict):
        return {"http": code, "body": str(r)[:500]}
    return {k: (round(r[k] / 2**30, 2) if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) else r.get(k)) for k in KEYS}


def server_lines_since(name, offset):
    with open(SIDES[name]["log"], encoding = "utf-8", errors = "replace") as fh:
        fh.seek(offset)
        return fh.read()


def llama_log_excerpt(name):
    home = side_env(name)["UNSLOTH_STUDIO_HOME"]
    files = sorted(glob.glob(os.path.join(home, "logs", "llama-server", "*")), key = os.path.getmtime)
    if not files:
        return None, []
    pat = re.compile(r"load_mode|lazy|offload|per_layer|model buffer|Mapped|mmap|error|failed|KV buffer|llama_model_load|device", re.I)
    with open(files[-1], encoding = "utf-8", errors = "replace") as fh:
        lines = [l.rstrip() for l in fh if pat.search(l)]
    return files[-1], lines[:120]


def load(name, scenario, extra = None):
    offset = os.path.getsize(SIDES[name]["log"])
    body = {"model_path": MODEL, "gguf_variant": VARIANT, "max_seq_length": 32768, "cache_type_kv": "q8_0", **(extra or {})}
    t0 = time.time()
    code, r = api(name, "POST", "/api/inference/load", body, timeout = 3600)
    took = round(time.time() - t0, 1)
    new = server_lines_since(name, offset)
    starts = [l for l in new.splitlines() if "Starting llama-server" in l]
    notes = [l for l in new.splitlines() if re.search(r"Overriding the unmapped|Lookup tables|lazy|GB is available", l)]
    argv = starts[-1] if starts else ""
    flags = re.findall(r"--(?:load-mode|lazy-mode|device|gpu-layers|fit|n-gpu-layers) \S+|-ngl \S+", argv)
    status = api(name, "GET", "/api/inference/status")[1]
    path, excerpt = llama_log_excerpt(name)
    out = {
        "http": code, "seconds": took, "detail": str(r.get("detail") if isinstance(r, dict) else r)[:600] if code != 200 else None,
        "flags": flags, "notes": notes[-6:], "argv": argv[-2500:],
        "active_model": (status or {}).get("active_model") if isinstance(status, dict) else None,
        "llama_log": path, "llama_log_excerpt": excerpt,
    }
    with open(os.path.join(OUT, f"llama-{scenario}-{name}.log.txt"), "w", encoding = "utf-8") as fh:
        fh.write("\n".join(excerpt))
    api(name, "POST", "/api/inference/unload", {"model_path": MODEL}, timeout = 600)
    time.sleep(10)
    return out


def shoot(name, scenario):
    if not E.get("PW_PY"):
        return "no playwright"
    prefix = os.path.join(OUT, f"ui-{scenario}-{name}")
    r = subprocess.run(
        [E["PW_PY"], os.path.join(os.path.dirname(__file__), "shoot.py"), str(SIDES[name]["port"]),
         SIDES[name]["token"], prefix, LABEL, VARIANT, "32768"],
        capture_output = True, text = True, timeout = 600,
    )
    return (r.stdout + r.stderr)[-1500:]


def hog_to(target_gib):
    avail = probe().get("avail_mib") or 0
    size = max(0.0, avail / 1024 - target_gib)
    if size < 1:
        return None, avail
    proc = subprocess.Popen(
        [E["STUDIO_PY"], os.path.join(os.path.dirname(__file__), "hog.py"), f"{size:.1f}"],
        stdout = subprocess.PIPE, text = True,
    )
    log("hog:", proc.stdout.readline().strip())
    time.sleep(5)
    return proc, avail


LOADS = {"default": {}, "manual20": {"gpu_memory_mode": "manual", "gpu_layers": 20}}
HOG = {"proc": None}


def settle(limit = 240):
    """Poll available RAM until two readings 10 s apart differ by under 1 GiB."""
    last = probe().get("avail_mib") or 0
    t0 = time.time()
    while time.time() - t0 < limit:
        time.sleep(10)
        now = probe().get("avail_mib") or 0
        if abs(now - last) < 1024:
            return now
        last = now
    return last


def rehog(tag):
    """Fresh hog before each step, sized from a settled reading, so every side sees the same free RAM."""
    for s in SIDES:
        api(s, "POST", "/api/inference/unload", {"model_path": MODEL}, timeout = 600)
    if HOG["proc"]:
        HOG["proc"].kill()
        HOG["proc"].wait()
        HOG["proc"] = None
    settle()
    if tag == "pressure":
        HOG["proc"], _ = hog_to(float(E.get("TARGET_AVAIL_GIB", "24")))
    return settle()


def scenario(tag):
    rec = {"probe": probe(), "estimates": {}, "loads": {}, "ui": {}}
    log(tag, "probe", rec["probe"])
    rec["avail_before_estimates_mib"] = rehog(tag)
    rec["estimates"] = {c: {s: estimate(s, ex) for s in SIDES} for c, ex in ESTIMATES.items()}
    log(tag, "estimates", json.dumps(rec["estimates"]))
    rec["ui"] = {s: shoot(s, tag) for s in SIDES}
    save()
    for cfg, extra in LOADS.items():
        if tag == "fits" and cfg != "default":
            continue
        for s in SIDES:
            avail = rehog(tag)
            est = estimate(s, extra)
            out = load(s, f"{tag}-{cfg}", extra)
            out.update(avail_mib = avail, estimate = est)
            rec["loads"][f"{cfg}-{s}"] = out
            log(tag, cfg, s, "avail", avail, "estimate on_disk", est.get("lookup_table_on_disk"),
                "launch", out["http"], out["flags"], out["seconds"], "s")
            save()
    RESULTS["scenarios"][tag] = rec
    save()


def main():
    for s in SIDES:
        start(s)
    for s in SIDES:
        ok = wait_health(s)
        log("health", s, ok)
        if not ok:
            print(open(SIDES[s]["log"], encoding = "utf-8", errors = "replace").read()[-5000:])
            sys.exit(1)
        auth(s)
        RESULTS.setdefault("system", {})[s] = api(s, "GET", "/api/system")[1]
    save()
    try:
        for tag in E.get("SCENARIOS", "fits,pressure").split(","):
            scenario(tag)
    finally:
        if HOG["proc"]:
            HOG["proc"].kill()
        for s in SIDES:
            SIDES[s]["proc"].kill()
        save()


main()
