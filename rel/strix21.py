#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""strix21.py WORK : lowest free GPU memory of two new Studio plans for Qwen4 on a Radeon 8060S with 64 GB of RAM (pool of 31,438 MiB, the rest is held by ballast.py). The plans count the lookup table as system RAM.
S UD-IQ3_XXS, 1 slot, MTP, picture model on the GPU (today 55,552 tokens)      T UD-Q3_K_XL, 4 slots, MTP, picture model on the GPU (today 244,736 tokens without the drafter)
Each start as in run21.py: a prompt that fills 95% of the context, 4 chats at once, a picture, 4 long chats, two pictures, a repeated text, 4 repeated texts.
LIMITS, written before the first run (o2 r21, 2026-12-24 05:40 PST): lowest free of the pool at least 512 MiB (the RAM and the GPU are one memory here, so more than the 256 MiB of a graphics card), no failed allocation or request, the context is really the plan's, pictures read correctly."""
import concurrent.futures as cf, json, os, re, signal, subprocess, sys, time, urllib.request
import xe
W = os.path.abspath(sys.argv[1]); O = W + "/out"; H = os.path.dirname(os.path.abspath(__file__)); os.makedirs(O, exist_ok=True); T = "b13656-mix-852f67f"; REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % T
os.environ["LEAN_OUT"] = O + "/run"; os.environ["CARD_DIR"] = "/nonexistent"; sys.argv = ["run21.py"]; import run21 as R
def say(*a): l = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(l, flush=True); open(O + "/REPORT.txt", "a").write(l + "\n")
import glob
DV = [d for d in glob.glob("/sys/class/drm/card*/device") if os.path.exists(d + "/mem_info_gtt_used")]
s = json.load(urllib.request.urlopen(REL + "llama-prebuilt-sha256.json", timeout=120))["artifacts"]; n = "app-%s-linux-x64-rocm-gfx1151.tar.gz" % T; M = json.load(open(H + "/model_sha.json")); jobs = [(REL + n, W + "/dl/" + n, s[n]["sha256"])]
for k, (sha, _size) in M.items():
    repo, rest = k.split("@"); rev, path = rest.split("/", 1); jobs.append(("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, path), W + "/m/" + os.path.basename(path), sha))
with cf.ThreadPoolExecutor(4) as ex: [say(f.result()) for f in [ex.submit(xe.fetch, *j) for j in jobs]]
B = xe.unpack(W + "/dl/" + n, W + "/bins"); E = dict(os.environ, LD_LIBRARY_PATH=B, CUDA_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0"); os.environ.update(CUDA_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0"); hip = next(os.path.join(B, f) for f in sorted(os.listdir(B)) if f.startswith("libamdhip64.so"))
def dev():
    o = subprocess.run([B + "/llama-server", "--list-devices"], env=E, capture_output=True, text=True, timeout=300); t = o.stdout + o.stderr; m = re.search(r"ROCm0: .*?\((\d+) MiB, (\d+) MiB free\)", t)
    if not m: say("NO CARD", t[-600:]); sys.exit(3)
    return int(m[1]), int(m[2])
total = dev()[0]; used = lambda: sum(int(open(d + "/mem_info_%s_used" % k).read()) for d in DV for k in ("vram", "gtt"))
R.rd = lambda k: total << 20 if k == "vram_total" else used() if k == "vram_used" else 0  # one pool: video memory and GTT together
lf = O + "/hold.log"; p = subprocess.Popen([sys.executable, "-u", H + "/ballast.py", "31438"], env=dict(E, BALLAST_HIPLIB=hip), stdout=open(lf, "w"), stderr=subprocess.STDOUT)
for _ in range(300):
    if "READY" in open(lf).read() or p.poll() is not None: break
    time.sleep(1)
say(open(lf).read().strip().replace("\n", " | ")[-300:]); say("pool held (total, free)", dev(), "by sysfs", (total << 20) - used() >> 20)
os.makedirs(R.OUT, exist_ok=True); full = sys.stdout
for c in ("T", "S"):
    for r in (1, 2): R.session(B, W + "/m", c, r); x = json.load(open("%s/%s_r%d.json" % (R.OUT, c, r))); say(c, r, "lowest free", x["low"], "of", x["free0"], "by part", {k: v[0] for k, v in x["phases"].items() if k != "end"}, "ctx", x["n_ctx"], x["n_seq"], "fill", [(q["n"], q["pp_ms"], q["dec"]) for q in x["req"].get("fill", [])], "pictures", [q["number_ok"] for k in ("picture", "2 pictures") for q in x["req"].get(k, [])], "drafts", x["drafts"][-6:], "rss", x.get("rss_hwm"), x["err"], x["bad"][:1])
say("ballast alive to the end:", p.poll() is None); p.send_signal(signal.SIGTERM); p.wait(); V = [json.load(open("%s/%s_r%d.json" % (R.OUT, c, r))) for c in "TS" for r in (1, 2)]
say("VERDICT", "HOLDS" if all(x["low"] >= 512 and not x["err"] and not x["bad"] for x in V) else "FAILS", [(x["cell"], x["round"], x["low"]) for x in V]); say("DONE")
