#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r184g.py --work W --os linux|windows --budget-min M : gfx1151 env-only A/B of GGML_CUDA_INPUT_BATCH=1 (all) and
GGML_CUDA_MOE_SCALE_REDUCE=1 (Gemma-4 only) on the HIP llama.cpp prebuilt Studio installs (unslothai/llama.cpp b13171-mix-036ab38).

Steps: host info -> Studio's own resolver (install_llama_prebuilt.py --resolve-prebuilt, informational) -> download + sha256 the
pinned asset -> marker grep of the HIP library -> public GGUFs (pinned revision, sha256 = LFS) -> per cell: engagement pass (stock +
flag, GGML_CUDA_INPUT_BATCH_STATS=1, 1 round pp8k d0) and matrix (stock / flag / stock_aa x pp8k d0 chat x 3 rotated rounds, fresh
server per launch, greedy) with qbench.py (unchanged) -> summ184.py (unchanged; capture gate replaced by a fixed-argv gate json)
-> SUMMARY.md. One fixed argv for every arm; only env differs."""
import argparse, hashlib, json, os, platform, re, shutil, signal, subprocess, sys, tarfile, threading, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = "b13171-mix-036ab38"
ASSET = {"linux": ("app-b13171-mix-036ab38-linux-x64-rocm-gfx1151.tar.gz", 187833849,
                   "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b"),
         "windows": ("app-b13171-mix-036ab38-windows-x64-rocm-gfx1151.zip", 128023716,
                     "f38f73d4694f337200eb9eeb9203dc3e11d55cbb143e81c57155334e3e385def")}
MODELS = {
    "g26": [("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", 17010980576,
             "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c", "c099eb48e663fd284577b04978a94ffccb261841")],
    "q4iq3": [("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", 17214963808,
               "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"),
              ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", 11520258240,
               "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", "3260a77d6f04ad2a5b227b1915b6a1d148140fad")]}
IB, SR = "GGML_CUDA_INPUT_BATCH", "GGML_CUDA_MOE_SCALE_REDUCE"
PINS = {"g26": {IB: "1", SR: "1"}, "q4iq3": {IB: "1"}}
PORT = int(os.environ.get("R184G_PORT", "18531"))
T0 = time.time()

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--os", required=True, choices=("linux", "windows"))
ap.add_argument("--budget-min", type=float, default=130)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--cells", default="g26,q4iq3")
A = ap.parse_args()
W = A.work
O = os.path.join(W, "out", "r184g")
os.makedirs(O, exist_ok=True)
WIN = A.os == "windows"
LOGF = open(os.path.join(O, "driver.log"), "a", encoding="utf-8")
STATUS = {"os": A.os, "tag": TAG, "asset": ASSET[A.os][0], "cells": {}, "notes": []}


def log(*a):
    s = "[%6.0f s] %s" % (time.time() - T0, " ".join(str(x) for x in a))
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()


def save():
    json.dump(STATUS, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)


def left_min():
    return A.budget_min - (time.time() - T0) / 60


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, timeout=120, env=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, encoding="utf-8", errors="replace")
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:   # noqa: BLE001
        return -1, repr(e)


for k in list(os.environ):
    if k.startswith(("GGML_", "LLAMA_", "UNSLOTH_")) or k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        os.environ.pop(k, None)
masks = {k: os.environ.pop(k) for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
         if k in os.environ}
STATUS["masks_dropped"] = masks
STATUS["host"] = {"node": platform.node(), "platform": platform.platform(), "cpus": os.cpu_count(), "runner": os.environ.get("RUNNER_NAME"),
                  "free_disk_gib": round(shutil.disk_usage(W).free / 2**30, 1)}
log("host", STATUS["host"], "masks dropped", masks)
save()

# ---------------------------------------------------------------- 1. Studio's own resolver (informational)
inst = os.path.join(HERE, "studio", "install_llama_prebuilt.py")
res = {}
for lab, extra in (("auto", []), ("rocm", ["--llama-backend", "rocm"])):
    rc, out = run([sys.executable, inst, "--resolve-prebuilt", "--output-format", "json", "--rocm-gfx", "gfx1151"] + extra, 240)
    open(os.path.join(O, "resolve_%s.log" % lab), "w", encoding="utf-8").write(out)
    j = None
    for ln in out.splitlines()[::-1]:
        if ln.startswith("{"):
            try:
                j = json.loads(ln); break
            except ValueError:
                pass
    res[lab] = {"rc": rc, "json": j}
    log("studio resolve", lab, rc, j)
STATUS["studio_resolve"] = res
save()

# ---------------------------------------------------------------- 2. binary
name, size, sha = ASSET[A.os]
DRY = os.environ.get("R184G_DRY") == "1"
B = os.path.join(W, "llama")
os.makedirs(B, exist_ok=True)
ap_ = os.path.join(W, name)
url = "https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (TAG, name)
if DRY:
    shutil.copytree(os.environ["R184G_FAKEBIN"], os.path.join(B, "bin"), dirs_exist_ok=True); rc, h = 0, sha
else:
    rc = subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "10", "-o", ap_, url]).returncode
    h = sha256(ap_) if os.path.exists(ap_) else None
log("asset", name, "curl rc", rc, "sha ok", h == sha)
if h != sha:
    STATUS["fatal"] = "asset sha mismatch %s" % h; save(); sys.exit(4)
if DRY:
    pass
elif name.endswith(".zip"):
    zipfile.ZipFile(ap_).extractall(B)
else:
    tarfile.open(ap_).extractall(B)
exe = "llama-server.exe" if WIN else "llama-server"
srv = None
for root, _, files in os.walk(B):
    if exe in files:
        srv = os.path.join(root, exe); break
BIN = os.path.dirname(srv)
hip = [os.path.join(BIN, f) for f in os.listdir(BIN) if re.match(r"(lib)?ggml-hip\.(so|dll)", f)]
mk = {}
for f in hip:
    data = open(f, "rb").read()
    mk[os.path.basename(f)] = {m: data.count(m.encode()) for m in (IB, SR, "runs inside the expert reduction")}
STATUS["bin"] = BIN; STATUS["marker_grep"] = mk; STATUS["asset_sha256"] = h
log("marker grep", mk)
honoured = {m: any(v[m] > 0 for v in mk.values()) for m in (IB, SR)}
STATUS["honoured"] = honoured
env_bin = dict(os.environ)
if not WIN:
    env_bin["LD_LIBRARY_PATH"] = BIN
else:
    env_bin["PATH"] = BIN + os.pathsep + env_bin.get("PATH", "")
for lab, args in (("version", ["--version"]), ("devices", ["--list-devices"])):
    rc, out = run([srv] + args, 300, env_bin)
    open(os.path.join(O, lab + ".txt"), "w", encoding="utf-8").write(out)
    log(lab, rc, " | ".join(l.strip() for l in out.splitlines() if l.strip())[-400:])
save()

# ---------------------------------------------------------------- 3. models (parallel curl, sha256)
M = os.path.join(W, "models")
os.makedirs(M, exist_ok=True)
cells = [c for c in A.cells.split(",") if c]
jobs = []
for c in cells:
    for repo, path, sz, sh, rev in MODELS[c]:
        dest = os.path.join(M, os.path.basename(path))
        u = "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, path)
        jobs.append((c, dest, sz, sh, u))
log("free disk GiB", round(shutil.disk_usage(M).free / 2**30, 1), "need", round(sum(j[2] for j in jobs) / 2**30, 1))
mres = {}


def fetch(j):
    c, dest, sz, sh, u = j
    t = time.time()
    if DRY:
        open(dest, "wb").write(b"GGUF" + os.path.basename(dest).encode())
        mres[dest] = {"cell": c, "rc": 0, "sha_ok": True, "dry": True}; return
    rc = subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "10", "-C", "-", "-o", dest, u]).returncode
    dt = time.time() - t
    ok = os.path.exists(dest) and os.path.getsize(dest) == sz
    hh = sha256(dest) if ok else None
    mres[dest] = {"cell": c, "rc": rc, "s": round(dt, 1), "MBps": round(sz / max(dt, 1) / 1e6, 1), "sha_ok": hh == sh}
    log("model", os.path.basename(dest), mres[dest])


th = [threading.Thread(target=fetch, args=(j,)) for j in jobs]
[t.start() for t in th]
[t.join() for t in th]
STATUS["models"] = mres
save()
MODEL = {}
for c in cells:
    ds = [os.path.join(M, os.path.basename(p)) for _, p, _, _, _ in MODELS[c]]
    if all(mres.get(d, {}).get("sha_ok") for d in ds):
        MODEL[c] = ds[0]
    else:
        STATUS["cells"][c] = {"state": "SKIPPED", "why": "model download / sha failed"}
log("models ready", MODEL)

# ---------------------------------------------------------------- 4. qbench (unchanged module; Windows: process-group shims)
sys.path.insert(0, HERE)
import qbench  # noqa: E402
if WIN:
    def _killpg(pid, sig):
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    os.killpg = _killpg
    os.getpgid = lambda pid: -1
    if not hasattr(signal, "SIGKILL"):
        signal.SIGKILL = signal.SIGTERM
ARGV = ["-ngl", "99", "-fa", "on", "-c", "32768", "--parallel", "2", "-b", "2048", "-ub", "2048", "-lm", "none", "-t", "8", "--jinja"]
STATUS["argv"] = ARGV
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
GPU_LABEL = "gfx1151 Radeon 8060S %s" % A.os
summ = os.path.join(HERE, "summ184.py")
os.makedirs(os.path.join(O, "cap"), exist_ok=True)


def plan(c, kind):
    pins = {k: v for k, v in PINS[c].items() if honoured[k]}
    cmd = [srv, "-m", MODEL[c]] + ARGV + ["--host", "127.0.0.1", "--port", str(PORT)]
    base = {} if WIN else {"LD_LIBRARY_PATH": BIN}
    if WIN:
        base["PATH"] = BIN + os.pathsep + os.environ.get("PATH", "")
    if kind == "eng":
        st = {"GGML_CUDA_INPUT_BATCH_STATS": "1"}
        arms = [("stock", dict(base, **st)), ("flag", dict(base, **st, **pins))]
        rounds, scens = 1, ["pp8k", "d0"]
    else:
        arms = [("stock", dict(base)), ("flag", dict(base, **pins)), ("stock_aa", dict(base))]
        rounds, scens = A.rounds, ["pp8k", "d0", "chat"]
    return {"prompts": os.path.join(HERE, "prompts.json"), "rounds": rounds, "scenarios": scens,
            "arms": [{"name": n, "cmd": cmd, "env": e, "port": PORT, "ready_s": 1200, "extra_body": NOTHINK, "cwd": BIN}
                     for n, e in arms],
            "meta": {"cell": c, "kind": kind, "argv": ARGV, "pins": pins}}, pins


for c in cells:
    if c not in MODEL:
        continue
    if left_min() < 35:
        STATUS["cells"][c] = {"state": "SKIPPED", "why": "budget: %.0f min left" % left_min()}; log("SKIP", c, "budget"); save(); continue
    p_eng, pins = plan(c, "eng")
    exp = dict(PINS[c])
    gate = {"cell": c, "expected": {k: v for k, v in exp.items() if honoured[k]}, "torch": {"stock": True, "flag": True},
            "pins": {"stock": [], "flag": sorted(pins), "mainflag": []},
            "state": "PASS", "why": "fixed argv (no Studio capture), env-only: flag adds %s" % ",".join(sorted(pins))}
    json.dump(gate, open(os.path.join(O, "cap", c + "_gate.json"), "w", encoding="utf-8"), indent=1)
    E = os.path.join(O, c + "_eng")
    os.makedirs(E, exist_ok=True)
    json.dump(p_eng, open(os.path.join(E, "plan.json"), "w", encoding="utf-8"), indent=1)
    t = time.time()
    os.environ.pop("QB_WARM_PP8K", None)
    qbench.run(os.path.join(E, "plan.json"), E)
    log("eng", c, "%.0f s" % (time.time() - t))
    D = os.path.join(O, c)
    os.makedirs(D, exist_ok=True)
    p_mx, _ = plan(c, "mx")
    json.dump(p_mx, open(os.path.join(D, "plan.json"), "w", encoding="utf-8"), indent=1)
    os.environ["QB_WARM_PP8K"] = "1"
    t = time.time()
    qbench.run(os.path.join(D, "plan.json"), D)
    log("matrix", c, "%.0f s" % (time.time() - t))
    STATUS["cells"][c] = {"state": "RUN", "pins": pins, "eng_s": None, "mx_s": round(time.time() - t)}
    save()

# ---------------------------------------------------------------- 5. md5 identity + engagement lines + summary
RX_SR = re.compile(r"runs inside the expert reduction \(GGML_CUDA_MOE_SCALE_REDUCE=1\)")
RX_IB = re.compile(r"input_batch\w*: \d+ input batches, \d+ inputs")
extra = []
for c in cells:
    E = os.path.join(O, c + "_eng"); D = os.path.join(O, c)
    eng = {}
    for a in ("stock", "flag"):
        p = os.path.join(E, "srv_%s_r0.log" % a)
        tx = open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""
        eng[a] = {"SR_line": bool(RX_SR.search(tx)), "IB_line": bool(RX_IB.search(tx)),
                  "rocm_buffer": [l.strip() for l in tx.splitlines() if "model buffer size" in l][:3]}
    md5 = {}
    rp = os.path.join(D, "rows.jsonl")
    if os.path.exists(rp):
        for ln in open(rp, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("status") == "ok":
                md5[(r["arm"], r["round"], r["scen"], r.get("turn", 0))] = hashlib.md5(r.get("text", "").encode("utf-8")).hexdigest()
    keys = [k for k in md5 if k[0] == "stock"]
    stable = [k for k in keys if md5.get(("stock_aa",) + k[1:]) == md5[k]]
    same = [k for k in stable if md5.get(("flag",) + k[1:]) == md5[k]]
    diff = [k for k in stable if ("flag",) + k[1:] in md5 and md5[("flag",) + k[1:]] != md5[k]]
    flag_vs_stock_all = sum(1 for k in keys if md5.get(("flag",) + k[1:]) == md5[k])
    STATUS["cells"].setdefault(c, {})
    STATUS["cells"][c].update({"engagement": eng, "md5": {"stock_cells": len(keys), "stable": len(stable), "flag_identical": len(same),
                                                         "flag_differs": len(diff), "flag_eq_stock_all_cells": flag_vs_stock_all}})
    extra.append("- %s: engagement (separate launch, STATS=1): stock SR line %s, flag SR line %s; IB stats line stock %s flag %s; "
                 "md5: stable cells (stock == stock_aa) %d/%d, flag identical on %d, differs on %d; flag == stock on %d/%d of all cells"
                 % (c, eng["stock"]["SR_line"], eng["flag"]["SR_line"], eng["stock"]["IB_line"], eng["flag"]["IB_line"],
                    len(stable), len(keys), len(same), len(diff), flag_vs_stock_all, len(keys)))
save()
env_s = dict(os.environ, GPU_LABEL=GPU_LABEL)
rc, out = run([sys.executable, "-I", summ, O], 300, env_s)
open(os.path.join(O, "summ184.out"), "w", encoding="utf-8").write(out)
s184 = open(os.path.join(O, "SUMMARY184.md"), encoding="utf-8").read() if os.path.exists(os.path.join(O, "SUMMARY184.md")) else out
hdr = ["# gfx1151 %s: GGML_CUDA_INPUT_BATCH=1 (all) + GGML_CUDA_MOE_SCALE_REDUCE=1 (Gemma-4) env-only A/B" % A.os, "",
       "- binary: unslothai/llama.cpp release %s, asset %s (sha256 %s)" % (TAG, name, h),
       "- Studio resolver on this host (f03d384 install_llama_prebuilt.py --resolve-prebuilt --rocm-gfx gfx1151): auto %s; rocm %s" % (
           (res.get("auto", {}).get("json") or {}).get("asset"), (res.get("rocm", {}).get("json") or {}).get("asset")),
       "- marker grep (count): %s; honoured: %s" % (json.dumps(mk), honoured),
       "- argv (all arms, fixed, not a Studio capture): llama-server -m MODEL %s --host 127.0.0.1 --port %d" % (" ".join(ARGV), PORT),
       "- rounds %d rotated, fresh server per launch, greedy (temperature 0, seed 1), thinking off; untimed warm-up + untimed pp8k per launch"
       % A.rounds,
       "- host: %s; masks dropped %s" % (STATUS["host"], masks), ""] + extra + [""]
open(os.path.join(O, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(hdr) + "\n" + s184)
print("\n".join(hdr)); print(s184)
STATUS["done"] = True
save()
log("=== R184G DONE ===")
