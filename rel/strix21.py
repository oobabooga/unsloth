#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""strix21.py WORK : lowest free GPU memory of two new Studio plans for Qwen4 on a Radeon 8060S with 64 GB of RAM (pool of 31,438 MiB, the rest is held by ballast.py). The plans count the lookup table as system RAM.
S UD-IQ3_XXS, 1 slot, MTP, picture model on the GPU (today 55,552 tokens)      T UD-Q3_K_XL, 4 slots, MTP, picture model on the GPU (today 244,736 tokens without the drafter)
U UD-Q4_K_XL, 4 slots, MTP, 208,384 tokens: the plan of today, which row 670 keeps (some experts and the picture model in system RAM)
THIS RUN (lc) asks one question: does a 64 GB PC swap? The first run left the load only 53,700 MiB of RAM, because the ballast that holds the pool to 31,438 MiB takes 70,800 of the runner's 128 GB. A 64 GB PC has 61,412. So the ballast holds 7,717 MiB less here; the launch lines of S and T are fixed, U's --fit-target is raised by the same amount, so the loads take what they take on the PC. S and T are the final plans (the pinned input tables count as GPU memory).
S and T also read 60 ordinary prompts before the repeated texts (rule of 06:43): the value that counts is the lowest free GPU memory of the last part, at least 256 MiB.
LIMIT for this run, written before it (06:50 PST): the pages swapped out while a load runs stay under 25,600 (100 MiB), MemAvailable stays above 1,024 MiB.
RAM: MemAvailable, swap used and pages swapped out 5 times a second. The runner has 128 GB, so the result is what the load TAKES (+ the lookup table, which is a mapped file and counts as available), to compare with the 61,412 MiB of a 64 GB PC.
Each start as in run21.py: a prompt that fills 95% of the context, 4 chats at once, a picture, 4 long chats, two pictures, a repeated text, 4 repeated texts.
LIMITS, written before the first run (o2 r21, 2026-12-24 05:50 PST): lowest free of the pool at least 256 MiB, no page swapped out, no failed allocation or request, the context is really the plan's, pictures read correctly."""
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
import threading
def mem(): v = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo")}; w = dict(l.split() for l in open("/proc/vmstat")); return v["MemAvailable"], v["SwapTotal"] - v["SwapFree"], int(w["pswpout"])
class Ram(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.on = True; s.a = mem(); s.low = s.a[0]; s.start()
    def run(s):
        while s.on: s.low = min(s.low, mem()[0]); time.sleep(0.2)
    def end(s): s.on = False; time.sleep(0.5); b = mem(); return dict(ram_available_start=s.a[0], ram_taken=s.a[0] - s.low, ram_available_low=s.low, swap_used=[s.a[1], b[1]], pages_swapped_out=b[2] - s.a[2])
total = dev()[0]; used = lambda: sum(int(open(d + "/mem_info_%s_used" % k).read()) for d in DV for k in ("vram", "gtt"))
R.rd = lambda k: total << 20 if k == "vram_total" else used() if k == "vram_used" else 0  # one pool: video memory and GTT together
lf = O + "/hold.log"; p = subprocess.Popen([sys.executable, "-u", H + "/ballast.py", "39155"], env=dict(E, BALLAST_HIPLIB=hip), stdout=open(lf, "w"), stderr=subprocess.STDOUT)
for _ in range(300):
    if "READY" in open(lf).read() or p.poll() is not None: break
    time.sleep(1)
say(open(lf).read().strip().replace("\n", " | ")[-300:]); say("pool held (total, free)", dev(), "by sysfs", (total << 20) - used() >> 20)
os.makedirs(R.OUT, exist_ok=True); full = sys.stdout
for c, n in (("S", 1), ("T", 1), ("U", 1)):
    for r in range(1, n + 1): w = Ram(); R.session(B, W + "/m", c, r); say("RAM", c, r, w.end()); x = json.load(open("%s/%s_r%d.json" % (R.OUT, c, r))); say(c, r, "lowest free", x["low"], "of", x["free0"], "by part", {k: v[0] for k, v in x["phases"].items() if k != "end"}, "ctx", x["n_ctx"], x["n_seq"], "fill", [(q["n"], q["pp_ms"], q["dec"]) for q in x["req"].get("fill", [])], "pictures", [q["number_ok"] for k in ("picture", "2 pictures") for q in x["req"].get(k, [])], "drafts", x["drafts"][-6:], "rss", x.get("rss_hwm"), x["err"], x["bad"][:1])
say("ballast alive to the end:", p.poll() is None); p.send_signal(signal.SIGTERM); p.wait(); V = [json.load(open("%s/%s_r%d.json" % (R.OUT, c, r))) for c, r in (("S", 1), ("T", 1), ("U", 1))]
say("VERDICT", "HOLDS" if all(x["low"] >= 256 and not x["err"] and not x["bad"] for x in V) else "FAILS", [(x["cell"], x["round"], x["low"]) for x in V]); say("DONE")
