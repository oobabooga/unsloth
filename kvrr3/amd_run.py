#!/usr/bin/env python3
"""amd_run.py: one user on 1 slot against the slot plans Studio makes on gfx1151 (HIP and Vulkan). Published r14.2 bundles; libllama + llama-server of r14.2 and
of r14.2 + f4.patch are built on the runner from the published source (ggml is unchanged by the patch). Studio's argv is captured plan-only with the real binaries."""
import concurrent.futures as cf, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import xe
W, M = os.path.abspath(sys.argv[1]), sys.argv[2]
O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); xe.load_shas(); log = xe.log
A = {k: xe.ASSETS["linux"][k] for k in ("u", "uvk")}
key = {"g26": "g26", "mg": "mg30"}[M]
jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for u, s in A.values()] + xe.model_jobs(W, [key], False)[0]
t0 = time.time()
with cf.ThreadPoolExecutor(8) as ex:
    bld = ex.submit(lambda: subprocess.run(["bash", os.path.join(HERE, "build.sh")], capture_output=True, text=True))
    cap = ex.submit(xe.capture_python, W, O)
    for f in [ex.submit(xe.fetch, *j) for j in jobs]:
        log(f.result())
    b = bld.result(); open(os.path.join(O, "build.log"), "w").write(b.stdout + b.stderr); log("build rc", b.returncode, b.stdout[-600:])
    py, gpu_ok = cap.result()
if "BUILD_OK" not in b.stdout:
    sys.exit("overlay build failed")
subprocess.run(["tar", "-xJf", os.path.join(O, "ov.tar.xz"), "-C", W], check=True)
log("setup %.0f s" % (time.time() - t0))
BIN = {}
for be, k in (("hip", "u"), ("vk", "uvk")):
    rel = xe.unpack(os.path.join(W, "dl", os.path.basename(A[k][0])), os.path.join(W, "bins", k)); BIN["rel" + be] = rel
    for n in ("r142", "f4"):
        d = os.path.join(W, "bins", n + be); shutil.copytree(rel, d, symlinks=True)
        for f in os.listdir(os.path.join(W, "ov", n)):
            p = os.path.join(d, f)
            if os.path.lexists(p):
                os.remove(p)
            shutil.copy2(os.path.join(W, "ov", n, f), p, follow_symlinks=False)
        BIN[n + be] = d
sha = lambda p: __import__("hashlib").sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
want = {n: {f: sha(os.path.join(W, "ov", n, f)) for f in sorted(os.listdir(os.path.join(W, "ov", n))) if not os.path.islink(os.path.join(W, "ov", n, f))} for n in ("r142", "f4")}
json.dump(want, open(os.path.join(HERE, "ov_sha.json"), "w"), indent=1); shutil.copy(os.path.join(HERE, "ov_sha.json"), O)  # kvb.py checks every running server against it
if any(want["r142"][f] == want["f4"][f] for f in want["f4"] if f.startswith("libllama.so")):
    sys.exit("the two overlays hold the same libllama")
for n, d in BIN.items():
    if not xe.has_gpu(xe.probe(n, d, O), vk=n.endswith("vk")):
        sys.exit("no GPU device in " + n)
src = os.path.join(W, "unsloth"); subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
log("studio", subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI"], capture_output=True, text=True).stdout.strip())
mp = os.path.join(W, "m", key, os.path.basename(xe.MODELS[key][0][2]))


def capture(tag, binn, *extra):
    j = os.path.join(O, "sargv", tag + ".json"); os.makedirs(os.path.dirname(j), exist_ok=True)
    e = xe.env_for(BIN[binn]); e["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"), "--fakebin", os.path.join(BIN[binn], "llama-server"),
                        "--model", mp, "--ctx", "0", "--label", tag, "--out-json", j] + list(extra), capture_output=True, text=True, env=e, timeout=900)
    open(j[:-5] + ".log", "w").write(r.stdout + r.stderr)
    d = json.load(open(j)) if os.path.exists(j) else {}
    if not d.get("argv"):
        log("CAPTURE FAILED", tag, (r.stdout + r.stderr)[-1500:]); return None
    av = xe.clean(d["argv"], os.path.dirname(mp)); env = {k: v for k, v in (d.get("env_added") or {}).items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_"))}
    av = ["-m", mp] + [x for i, x in enumerate(av) if x not in ("--video-fps", "--video-timestamp-interval") and (i == 0 or av[i - 1] not in ("--video-fps", "--video-timestamp-interval"))]
    log("PLAN", tag, " ".join(av[2:]), env); return av, env


sys.path.insert(0, HERE); import cells_amd  # noqa: E402
cells = cells_amd.make(M, capture, log)
json.dump({"cells": cells}, open(os.path.join(O, "plan.json"), "w"), indent=1)
rcs = []
for i, be in enumerate(("hip", "vk")):  # each backend gets an equal share of the time that is left
    left = (134 - (time.time() - t0) / 60) / (2 - i)
    names = [c["name"] for c in cells if c["name"].endswith("_" + be)]
    log("backend", be, "%.0f min" % left, names)
    rcs.append(subprocess.run([sys.executable, "-u", os.path.join(HERE, "kvb.py"), "--plan", os.path.join(O, "plan.json"), "--bins", ",".join("%s=%s" % kv for kv in BIN.items()),
                               "--out", os.path.join(O, "kvb"), "--cells", ",".join(names), "--deadline-min", "%.0f" % left]).returncode)
bad = cells_amd.check(os.path.join(O, "kvb"), M, log)
log("kvb rc", rcs, "problems", bad); print("AMD_RUN_DONE" if not any(rcs) and not bad else "AMD_RUN_FAILED")
