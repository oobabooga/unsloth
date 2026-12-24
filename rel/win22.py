#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""win22.py WORK: the plans of strix22.py with the Windows package: Qwen4 UD-Q3_K_XL on a Radeon 8060S, 244,736 tokens without the MTP drafter against 208,384 and 244,736 with it. Public files only, no token."""
import concurrent.futures as cf, json, os, re, subprocess, sys, urllib.request
import xe
W = os.path.abspath(sys.argv[1]); O = os.path.join(W, "out"); H = os.path.dirname(os.path.abspath(__file__)); os.makedirs(O, exist_ok=True); T = "b13656-mix-852f67f"; REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % T
def say(*a): l = " ".join(map(str, a)); print(l, flush=True); open(O + "/REPORT.txt", "a", encoding="utf-8").write(l + "\n")
s = json.load(urllib.request.urlopen(REL + "llama-prebuilt-sha256.json", timeout=120))["artifacts"]; n = "app-%s-windows-x64-rocm-gfx1151.zip" % T; M = json.load(open(H + "/model_sha.json", encoding="utf-8")); jobs = [(REL + n, os.path.join(W, "dl", n), s[n]["sha256"])]
for k, (sha, _size) in M.items():
    repo, rest = k.split("@"); rev, path = rest.split("/", 1); jobs.append(("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, path), os.path.join(W, "m", os.path.basename(path)), sha))
with cf.ThreadPoolExecutor(4) as ex: [say(f.result()) for f in [ex.submit(xe.fetch, *j) for j in jobs]]
B = xe.unpack(os.path.join(W, "dl", n), os.path.join(W, "bins")); o = subprocess.run([os.path.join(B, "llama-server.exe"), "--list-devices"], env=xe.env_for(B), capture_output=True, text=True, timeout=300); t = o.stdout + o.stderr; say("devices", re.findall(r"ROCm0: [^\n]*", t) or t[-500:])
if "ROCm0" not in t: say("NO CARD"); sys.exit(3)
env = dict(os.environ, LEAN_OUT=os.path.join(O, "run")); r = subprocess.run([sys.executable, "-u", H + "/run22.py", "run", "strixwin", B, os.path.join(W, "m"), "4"], env=env, stdout=open(O + "/run22.txt", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
o = subprocess.run([sys.executable, H + "/run22.py", "judge", "strixwin", os.path.join(O, "run")], capture_output=True, text=True); say(o.stdout + o.stderr[-800:]); say("DONE" if "VERDICT" in o.stdout and r.returncode == 0 else "INCOMPLETE rc %s" % r.returncode)
