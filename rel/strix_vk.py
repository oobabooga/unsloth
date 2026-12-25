#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""strix_vk.py WORK : what Studio's new Vulkan plans for Qwen4 really take on a Radeon 8060S (unslothai/unsloth #26021 gave their context without a load over Vulkan).
V UD-IQ3_XXS, 304,128 tokens, 4 slots, MTP, picture model on the GPU (before: 201,216 tokens)     X UD-Q3_K_XL, 247,040 tokens, 4 slots, MTP, picture model on the GPU (before: 201,216)
Plans: Studio main a9fc58702 for a PC with 64 GB of RAM (31,438 MiB free for the GPU, 61,412 MiB of RAM available). The runner has 128 GB, nothing is held back: the result is what the start TAKES of both.
QUESTIONS: 1. does llama.cpp keep the lookup table (10,987 MiB) out of the GPU memory over Vulkan too? 2. does the plan fit: GPU memory (video memory + GTT) and system RAM.
Each start: normal chat, a prompt that fills 95% of the context, 4 chats at once, a picture, 4 long chats, two pictures, 60 prompts, a repeated text, 4 repeated texts. Lowest values up to the END.
LIMITS, written before the run (o2 r21, 2026-12-24 16:45 PST): the table is in a CPU buffer in the log; GPU memory taken <= 31,438 - 256 MiB; RAM taken (MemAvailable, the table is a mapped file and stays available) <= 61,412 - 1,024 MiB;
no failed allocation, no failed request, pictures read correctly. VOID: another program took more than 300 MiB of GPU memory at the end of the run than at its start."""
import concurrent.futures as cf, json, os, re, subprocess, sys, threading, time, urllib.request, glob
import xe
W = os.path.abspath(sys.argv[1]); O = W + "/out"; H = os.path.dirname(os.path.abspath(__file__)); os.makedirs(O, exist_ok=True); T = "b13656-mix-852f67f"; REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % T
os.environ["LEAN_OUT"] = O + "/run"; os.environ["CARD_DIR"] = "/nonexistent"; sys.argv = ["run21.py"]; import run21 as R
def say(*a): l = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(l, flush=True); open(O + "/REPORT.txt", "a").write(l + "\n")
DV = [d for d in glob.glob("/sys/class/drm/card*/device") if os.path.exists(d + "/mem_info_gtt_used")]
used = lambda: sum(int(open(d + "/mem_info_%s_used" % k).read()) for d in DV for k in ("vram", "gtt"))
s = json.load(urllib.request.urlopen(REL + "llama-prebuilt-sha256.json", timeout=120))["artifacts"]; n = "app-%s-linux-x64-vulkan.tar.gz" % T; M = json.load(open(H + "/model_sha.json")); jobs = [(REL + n, W + "/dl/" + n, s[n]["sha256"])]
for k, (sha, _size) in M.items():
    repo, rest = k.split("@"); rev, path = rest.split("/", 1); jobs.append(("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, path), W + "/m/" + os.path.basename(path), sha))
with cf.ThreadPoolExecutor(4) as ex: [say(f.result()) for f in [ex.submit(xe.fetch, *j) for j in jobs]]
B = xe.unpack(W + "/dl/" + n, W + "/bins"); E = dict(os.environ, LD_LIBRARY_PATH=B); o = subprocess.run([B + "/llama-server", "--list-devices"], env=E, capture_output=True, text=True, timeout=300); say("devices", re.findall(r"Vulkan\d+: [^\n]*", o.stdout + o.stderr))
if "Vulkan0" not in o.stdout + o.stderr: say("NO CARD", (o.stdout + o.stderr)[-600:]); sys.exit(3)
say(subprocess.run("dpkg-query -W -f '${Package} ${Version}\\n' mesa-vulkan-drivers libvulkan1; uname -r; cat /sys/class/drm/card*/device/mem_info_vram_total /sys/class/drm/card*/device/mem_info_gtt_total", shell=True, capture_output=True, text=True).stdout.replace("\n", " | "))
def raw(): m = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo")}; return dict(avail=m["MemAvailable"], swap=m["SwapTotal"] - m["SwapFree"])
class Ram(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.on = True; s.a = raw(); s.ph = {}; s.start()
    def run(s):
        while s.on:
            v = raw(); k = R.CUR.ph if R.CUR else "read"; q = s.ph.setdefault(k, dict(avail=v["avail"], swap=v["swap"])); q["avail"] = min(q["avail"], v["avail"]); q["swap"] = max(q["swap"], v["swap"]); time.sleep(0.2)
    def end(s): s.on = False; time.sleep(0.5); return s.a, raw(), s.ph
A = R.A; V = {}; os.makedirs(R.OUT, exist_ok=True); first = used()
for c in ("V", "X"):
    base = used(); R.rd = lambda k: base + (A[c]["free"] << 20) if k == "vram_total" else used() if k == "vram_used" else 0  # "free" = the plan's free memory minus what this start took
    w = Ram(); R.session(B, W + "/m", c, 1); a, b, ph = w.end(); x = json.load(open("%s/%s_r1.json" % (R.OUT, c))); lg = open("%s/srv_%s_r1.log" % (R.OUT, c), errors="replace").read()
    run = {k: v for k, v in ph.items() if k not in ("read", "end")}; low = min(v["avail"] for v in run.values()) if run else 0
    say(c, "BUFFERS", x["buffers"]); say(c, "TENSOR LINES", re.findall(r"[^\n]*(?:load_tensors|lookup|per_layer|engram)[^\n]*MiB[^\n]*", lg)[:12]); say(c, "clip", x["clip"][:2])
    V[c] = dict(ctx=x["n_ctx"], slots=x["n_seq"], gpu_taken=A[c]["free"] - x["low"], gpu_free_left=x["low"], ram_start=a["avail"], ram_taken=a["avail"] - low, ram_left_on_64gb=61412 - (a["avail"] - low), by_part={k: v[0] for k, v in x["phases"].items() if k != "end"}, ram_by_part={k: a["avail"] - v["avail"] for k, v in run.items()},
        fill=[(q["n"], q["pp_ms"], q["dec"]) for q in x["req"].get("fill", [])], drafts=x["drafts"][:6], err=x["err"], bad=x["bad"], pics=[q.get("number_ok") for k in ("picture", "2 pictures") for q in x["req"].get(k, [])], texts=[q["text"][:90] for q in x["req"].get("4 chats", [])])
    say(c, "VALUES", json.dumps(V[c])); time.sleep(5)
last = used(); say("GPU memory of other programs: start %d, end %d MiB" % (first >> 20, last >> 20))
for c, v in V.items():
    b = [k for k, t in (("gpu", v["gpu_free_left"] < 256), ("ram", v["ram_left_on_64gb"] < 1024), ("error", v["err"] or v["bad"]), ("pictures", not v["pics"] or not all(v["pics"]))) if t]
    say("VERDICT", c, "VOID" if abs(last - first) >> 20 > 300 else "FAILS %s" % b if b else "FITS", "GPU left", v["gpu_free_left"], "RAM left", v["ram_left_on_64gb"])
say("DONE")
