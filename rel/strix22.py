#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""strix22.py WORK: Studio's two plans for Qwen4 UD-Q3_K_XL on a Radeon 8060S with 31,438 MiB of free GPU memory: 208,384 tokens with the MTP drafter against 244,736 without it.
Published llama.cpp package, public model files (sha256 checked), no token. The rest of the GPU pool is held by ballast.py. Rule and limits: run22.py."""
import concurrent.futures as cf, json, os, re, signal, subprocess, sys, time, urllib.request
import xe
W = os.path.abspath(sys.argv[1]); O = W + "/out"; H = os.path.dirname(os.path.abspath(__file__)); os.makedirs(O, exist_ok=True); T = "b13656-mix-852f67f"; REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % T; FREE = 31438
def say(*a): l = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(l, flush=True); open(O + "/REPORT.txt", "a").write(l + "\n")
s = json.load(urllib.request.urlopen(REL + "llama-prebuilt-sha256.json", timeout=120))["artifacts"]; n = "app-%s-linux-x64-rocm-gfx1151.tar.gz" % T; M = json.load(open(H + "/model_sha.json")); jobs = [(REL + n, W + "/dl/" + n, s[n]["sha256"])]
for k, (sha, _size) in M.items():
    repo, rest = k.split("@"); rev, path = rest.split("/", 1); jobs.append(("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, path), W + "/m/" + os.path.basename(path), sha))
with cf.ThreadPoolExecutor(4) as ex: [say(f.result()) for f in [ex.submit(xe.fetch, *j) for j in jobs]]
B = xe.unpack(W + "/dl/" + n, W + "/bins"); E = dict(os.environ, LD_LIBRARY_PATH=B, CUDA_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0"); hip = next(os.path.join(B, f) for f in sorted(os.listdir(B)) if f.startswith("libamdhip64.so"))
def dev():
    o = subprocess.run([B + "/llama-server", "--list-devices"], env=E, capture_output=True, text=True, timeout=300); t = o.stdout + o.stderr; m = re.search(r"ROCm0: .*?\((\d+) MiB, (\d+) MiB free\)", t)
    if not m: say("NO CARD", t[-600:]); sys.exit(3)
    return int(m[1]), int(m[2])
def hold(target):
    lf = O + "/hold.log"; p = subprocess.Popen([sys.executable, "-u", H + "/ballast.py", str(target)], env=dict(E, BALLAST_HIPLIB=hip), stdout=open(lf, "w"), stderr=subprocess.STDOUT)
    for _ in range(300):
        if "READY" in open(lf).read() or p.poll() is not None: break
        time.sleep(1)
    say(open(lf).read().strip().replace("\n", " | ")[-300:]); return p
say("pool before (total, free)", dev(), "RAM", open("/proc/meminfo").read().split("\n")[2]); p = hold(FREE); f = dev()[1]
if abs(f - FREE) > 24: p.send_signal(signal.SIGTERM); p.wait(); time.sleep(3); p = hold(FREE + FREE - f)
say("pool held (total, free)", dev()); env = dict(E, LEAN_OUT=O + "/run"); env.pop("LD_LIBRARY_PATH")
r = subprocess.run([sys.executable, "-u", H + "/run22.py", "run", "strix", B, W + "/m", "3"], env=env, stdout=open(O + "/run22.txt", "w"), stderr=subprocess.STDOUT); say("ballast alive to the end:", p.poll() is None); p.send_signal(signal.SIGTERM); p.wait()
o = subprocess.run([sys.executable, H + "/run22.py", "judge", "strix", O + "/run"], capture_output=True, text=True); say(o.stdout + o.stderr[-800:]); say("DONE" if "VERDICT" in o.stdout and r.returncode == 0 else "INCOMPLETE rc %s" % r.returncode)
