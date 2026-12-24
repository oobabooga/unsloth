#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""strix21.py WORK : lowest free GPU memory of two new Studio plans for Qwen4 on a Radeon 8060S with 64 GB of RAM (pool of 31,438 MiB, the rest is held by ballast.py). The plans count the lookup table as system RAM.
S UD-IQ3_XXS, 1 slot, MTP, picture model on the GPU (today 55,552 tokens)      T UD-Q3_K_XL, 4 slots, MTP, picture model on the GPU (today 244,736 tokens without the drafter)
U UD-Q4_K_XL, 4 slots, MTP, 208,384 tokens: the plan of today, which row 670 keeps (some experts and the picture model in system RAM)
THIS RUN (ld) asks: WHO is swapped out on a PC with 64 GB of RAM, and is it more than with the plan of today? The run before (lc) had 4,570 and 7,738 MiB of RAM left at the lowest point, and still 1.5 and 2.0 GB of pages went out while S and T ran (265 pages while U ran, which takes as much). That broke its limit of 25,600 pages.
Y UD-Q3_K_XL, plan of main today: 244,736 tokens, 4 slots, no drafter, picture model in system RAM (its --fit-target is raised by the 7,717 MiB that the ballast holds less than on the PC)     Z UD-IQ3_XXS, plan of main today: 55,552 tokens, 8-bit K/V cache
Order: I (ballast alone, the model file read once, 3 minutes), Y, T, S, Z. Swap is read twice a second, for the machine and for each process (VmSwap), by part of the start.
LIMITS, written before this run (o2 r21, 2026-12-24 08:15 PST), all in MiB:
  "no swapping by the plan": the server's own VmSwap stays under 100 in T and S over the whole start, and pages read back from swap after the load (pswpin) stay under 100.
  "no worse than today": server VmSwap and swap-in of T at most those of Y + 100, S at most Z + 100.
  Neither holds: the plan must leave more RAM free; the next plan gives that back from the raised prompt cache (--cache-ram above 8,192).
  VOID: MemAvailable at the start of a load more than 600 MiB away from 61,412.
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
def vms(pid):
    try: t = open("/proc/%s/status" % pid).read()
    except OSError: return 0
    m = re.search(r"VmSwap:\s+(\d+)", t); return int(m[1]) >> 10 if m else 0
def every():
    r = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            v = vms(d)
            if v > 20:
                try: r.append((v, open("/proc/%s/comm" % d).read().strip()))
                except OSError: pass
    return sorted(r, reverse=True)[:8]
def raw(): m = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo")}; w = dict(l.split() for l in open("/proc/vmstat")); return dict(avail=m["MemAvailable"], free=m["MemFree"], file=m["Active(file)"] + m["Inactive(file)"], anon=m["AnonPages"], shmem=m["Shmem"], swap=m["SwapTotal"] - m["SwapFree"], out=int(w["pswpout"]) >> 8, back=int(w["pswpin"]) >> 8, server=vms(R.SRV) if R.SRV else 0, ballast=vms(p.pid) if p else 0)
p = None
class Ram(threading.Thread):  # per part of the start: [first, lowest or highest, last]
    def __init__(s): super().__init__(daemon=True); s.on = True; s.a = raw(); s.ph = {}; s.tr = []; s.start()
    def run(s):
        t0 = time.time()
        while s.on:
            v = raw(); k = R.CUR.ph if R.CUR else "read"; q = s.ph.setdefault(k, dict(avail=v["avail"], free=v["free"], server=0, ballast=0, out0=v["out"], back0=v["back"])); q["avail"] = min(q["avail"], v["avail"]); q["free"] = min(q["free"], v["free"]); q["server"] = max(q["server"], v["server"]); q["ballast"] = max(q["ballast"], v["ballast"]); q["out"] = v["out"] - q["out0"]; q["back"] = v["back"] - q["back0"]; s.tr.append([round(time.time() - t0, 1), k, *v.values()]); time.sleep(0.5)
    def end(s): s.on = False; time.sleep(0.7); b = raw(); return s.a, b, {k: {i: j for i, j in v.items() if i not in ("out0", "back0")} for k, v in s.ph.items()}
total = dev()[0]; used = lambda: sum(int(open(d + "/mem_info_%s_used" % k).read()) for d in DV for k in ("vram", "gtt"))
R.rd = lambda k: total << 20 if k == "vram_total" else used() if k == "vram_used" else 0  # one pool: video memory and GTT together
say("RAM before the ballast", raw(), every()); lf = O + "/hold.log"; p = subprocess.Popen([sys.executable, "-u", H + "/ballast.py", "39155"], env=dict(E, BALLAST_HIPLIB=hip), stdout=open(lf, "w"), stderr=subprocess.STDOUT)
for _ in range(300):
    if "READY" in open(lf).read() or p.poll() is not None: break
    time.sleep(1)
say(open(lf).read().strip().replace("\n", " | ")[-300:]); say("pool held (total, free)", dev(), "by sysfs", (total << 20) - used() >> 20)
os.makedirs(R.OUT, exist_ok=True); say("RAM with the ballast", raw(), every())
w = Ram(); f = W + "/m/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"; h = open(f, "rb", 0)
while h.read(1 << 24): pass
time.sleep(150); a, b, ph = w.end(); say("I ballast alone: start", a, "end", b, "parts", ph, "most in swap", every()); V = {}
for c in ("Y", "T", "S", "Z"):
    w = Ram(); t = threading.Timer(240, lambda c=c: say(c, "most in swap after 4 minutes", every())); t.start(); R.session(B, W + "/m", c, 1); t.cancel(); a, b, ph = w.end(); json.dump(w.tr, open("%s/ram_%s.json" % (R.OUT, c), "w")); x = json.load(open("%s/%s_r1.json" % (R.OUT, c)))
    say("RAM", c, "start", a, "end", b); say("RAM", c, "parts", json.dumps(ph)); say(c, "most in swap after the start", every())
    run = {k: v for k, v in ph.items() if k not in ("read", "load", "end")}; V[c] = dict(server=max(v["server"] for k, v in ph.items() if k != "end"), back=sum(v["back"] for v in run.values()), out=sum(v["out"] for v in run.values()), avail=min(v["avail"] for v in run.values()), start=a["avail"], low=x["low"], err=x["err"], bad=x["bad"][:1])
    say(c, "VALUES", json.dumps(V[c])); say(c, "lowest free", x["low"], "of", x["free0"], "by part", {k: v[0] for k, v in x["phases"].items() if k != "end"}, "ctx", x["n_ctx"], x["n_seq"], "fill", [(q["n"], q["pp_ms"], q["dec"]) for q in x["req"].get("fill", [])], "pictures", [q["number_ok"] for k in ("picture", "2 pictures") for q in x["req"].get(k, [])], "rss", x.get("rss_hwm"))
say("ballast alive to the end:", p.poll() is None); p.send_signal(signal.SIGTERM); p.wait()
void = [c for c, v in V.items() if abs(v["start"] - 61412) > 600]; fail = [c for c, v in V.items() if v["low"] < 256 or v["err"] or v["bad"]]
none = all(V[c]["server"] < 100 and V[c]["back"] < 100 for c in "TS"); same = all(V[n][k] <= V[o][k] + 100 for n, o in ("TY", "SZ") for k in ("server", "back"))
say("VERDICT", "VOID " + str(void) if void else "", "FAILS " + str(fail) if fail else "", "NO SWAPPING BY THE PLAN" if none else "SWAPS", "NO WORSE THAN TODAY" if same else "WORSE THAN TODAY"); say("DONE")
