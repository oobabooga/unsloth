#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r413.py: row 413, where does ROCm lose decode time against Vulkan on Strix Halo (Radeon 8060S, gfx1151)? Published llama.cpp packages only, no build. Linux and Windows.
speed   llama-server with the MTP drafter, the same launch line and prompts as run 51112186293 (Windows), so both systems can be laid side by side. Unit: ms per verify round
        (answer time / (tokens - accepted drafts - 1)), which takes out how many drafts were accepted. Arms: VK, HIP, their repeats (_aa), HIP with GGML_CUDA_DISABLE_GRAPHS=1
        (HIP_ng), on Windows also AMD_DIRECT_DISPATCH=1 (HIP_dd), and one start each without the drafter (VK_nd, HIP_nd).
prof    one short answer per backend, model and depth with the backend's own timer: GGML_VK_PERF_LOGGER=1, and the HIP runtime's GPU_CLR_PROFILE_OUTPUT (kernel times as a trace file).
        Kernel time per round by group; the rest of the untimed round is waiting between kernels plus the CPU.

THRESHOLDS, written before any run (12-22)
 cell    counts if both repeats are within 2% of their arm (ms per round, median of the rounds). Otherwise NOISY.
 Q1      the gap exists on this system if HIP's round is >= 3% longer than Vulkan's in a counted cell (d0, d16k; Gemma-4, Qwen4). No counted cell with a gap = row closed for this system.
 Q2      a switch (HIP_ng, HIP_dd, every --arm) PASSES if its round is >= 3% shorter than HIP's in at least one counted cell of BOTH models, no counted cell is > 1% longer, no start failed,
         and at least 80% of its texts equal HIP's (HIP_aa against HIP is the control). Otherwise FAIL.
 Q3      the step is NAMED if one group (or the waiting) holds at least half of HIP minus Vulkan in that cell. Otherwise the table is the answer and no single step is to blame.
 VOID    no kernel events in the HIP trace or no timing blocks from Vulkan: that profile is void, the speed part still counts. An arm on another device than its own is void.
"""
import argparse, collections, glob, hashlib, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); WIN = os.name == "nt"; X = ".exe" if WIN else ""; T0 = time.time(); PORT = 18441
for k in [k for k in os.environ if k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN") or k.startswith(("LLAMA_", "GGML_", "ROCBLAS_", "GPU_CLR"))]: os.environ.pop(k)
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/app-b13171-mix-036ab38-"
PK = {"HIP": (REL + "windows-x64-rocm-gfx1151.zip", "f38f73d4694f337200eb9eeb9203dc3e11d55cbb143e81c57155334e3e385def", 128023716), "VK": (REL + "windows-x64-vulkan.zip", "d2f37e8814f283af8f75ec906319995f8c0a18666cd93e35207f2776a6864280", 27361211)} if WIN else {
      "HIP": (REL + "linux-x64-rocm-gfx1151.tar.gz", "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b", 187833849), "VK": (REL + "linux-x64-vulkan.tar.gz", "92d24cc46f558e7c51b5233b97bea71b9a736ba904e91cf7114f34022b48e586", 32498094)}
HF = "https://huggingface.co/%s/resolve/%s/%s"; G, GR, Q4, QR = "unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
FL = {"gemma": [(HF % (G, GR, "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"), "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c", 17010980576), (HF % (G, GR, "mtp-gemma-4-26B-A4B-it.gguf"), "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b", 461766816)],
      "qwen4": [(HF % (Q4, QR, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6", 24719106144), (HF % (Q4, QR, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"), "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", 11520258240)]}
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--phases", default="speed,prof,judge"); ap.add_argument("--models", default="gemma,qwen4"); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--budget-min", type=float, default=110)
ap.add_argument("--dry-bin", help="dry run on the CPU: this folder plays both packages"); ap.add_argument("--dry-model"); ap.add_argument("--pack", action="append", default=[], help="HIP=url,sha256,size or VK=...: another published release"); ap.add_argument("--arm", action="append", default=[], help="NAME:K=V[,K=V]: one more ROCm arm, for example HIP_du:GGML_HIP_MMVQ_DENSE_UNROLL=8 on a release that has the switch"); ap.add_argument("--dry-prof", help="folder with hip.json and vk.txt that stand in for the timers")
a = ap.parse_args(); W = os.path.abspath(a.work); O = W + "/out"; os.makedirs(O, exist_ok=True); DRY = bool(a.dry_bin); S = {"system": sys.platform, "void": [], "speed": [], "prof": {}}
ARMS = [("VK", "VK", {}), ("HIP", "HIP", {}), ("HIP_ng", "HIP", {"GGML_CUDA_DISABLE_GRAPHS": "1"}), ("VK_aa", "VK", {}), ("HIP_aa", "HIP", {})] + ([("HIP_dd", "HIP", {"AMD_DIRECT_DISPATCH": "1"})] if WIN or DRY else [])
for x in a.arm: ARMS.append((x.split(":")[0], "HIP", dict(y.split("=", 1) for y in x.split(":", 1)[1].split(","))))
for x in a.pack: PK[x.split("=")[0]] = tuple(int(y) if y.isdigit() and i == 2 else y for i, y in enumerate(x.split("=", 1)[1].split(",")))
SW = [n for n, k, e in ARMS if e]
STORY = ["a lighthouse keeper", "two rival bakers", "an engineer who restores clocks"]; DEAD = {}
WIKI = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); L = 700 if DRY else 1; cut = lambda i, n: WIKI[60000 * i:60000 * i + (n * 4) // L]  # noqa: E731
P16 = lambda r: cut(4 + r, 16384) + "\n\nWrite an original story about a mountain village. Do not quote the text above."  # noqa: E731
P0 = lambda r: "Write an original story of about 600 words about %s." % STORY[r % 3]  # noqa: E731


def log(*x): print("[%6.0f]" % (time.time() - T0), *x, flush=True)
def save(): json.dump(S, open(O + "/r413.json", "w", encoding="utf-8"), indent=1)
def left(): return a.budget_min - (time.time() - T0) / 60


def fetch(url, sha, size):
    p = os.path.join(W, "dl" if "/releases/" in url else "m", os.path.basename(url)); os.makedirs(os.path.dirname(p), exist_ok=True)
    if not (os.path.exists(p) and os.path.getsize(p) == size):
        for _ in range(4):
            r = subprocess.run(["curl" + X, "-sSfL", "--retry", "5", "-C", "-", "-o", p, url], capture_output=True, text=True)
            if r.returncode == 0 and os.path.getsize(p) == size: break
            log("retry", os.path.basename(p), r.stderr[-200:]); time.sleep(10)
    h = hashlib.sha256(); f = open(p, "rb")
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    f.close()
    if h.hexdigest() != sha: raise RuntimeError("checksum of " + p)
    log("have", os.path.basename(p)); return p


def packs():
    if DRY: return {"HIP": a.dry_bin, "VK": a.dry_bin}
    r = {}
    for k, v in PK.items():
        z = fetch(*v); d = os.path.join(W, "bins", k); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        zipfile.ZipFile(z).extractall(d) if z.endswith(".zip") else tarfile.open(z).extractall(d, filter="data")
        r[k] = next(p for p, _, f in os.walk(d) if "llama-server" + X in f)
    return r


def env(d, k, **kw):   # as Studio starts it: the package folder first
    e = dict(os.environ, **kw); e.pop("HIP_PATH", None)
    if WIN: e["PATH"] = d + ";" + e["PATH"]
    else:
        e["LD_LIBRARY_PATH"] = d; icd = "/usr/share/vulkan/icd.d/radeon_icd.json"
        if k == "VK" and os.path.exists(icd): e["VK_DRIVER_FILES"] = e["VK_ICD_FILENAMES"] = icd   # never the software driver
    return e


def http(path, body=None, t=600):
    r = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"}); return json.loads(urllib.request.urlopen(r, timeout=t).read().decode("utf-8", "replace"))


def ask(msgs, n):
    j = http("/v1/chat/completions", {"messages": msgs, "max_tokens": n, "temperature": 0, "seed": 1, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}); t = j["timings"]; m = j["choices"][0]["message"]; x = (m.get("reasoning_content") or "") + (m.get("content") or "")
    acc = t.get("draft_n_accepted") or 0; rounds = max(1, t["predicted_n"] - 1 - acc)
    return {"pp": t.get("prompt_per_second"), "np": t.get("prompt_n"), "tps": t["predicted_per_second"], "n": t["predicted_n"], "dn": t.get("draft_n") or 0, "da": acc, "rounds": rounds, "ms": t["predicted_ms"] / rounds, "text": x, "md5": hashlib.md5(x.encode()).hexdigest()[:12]}


def line(d, k, model, files, nd=False, tool="llama-server"):
    c = [os.path.join(d, tool + X), "-m", files[0], "-fa", "on", "-c", "2048" if DRY else "40960", "-b", "2048", "-ub", "512", "--threads", "2" if DRY else "8", "--jinja", "--fit", "off", "--load-mode", "none", "--verbosity", "4"] + ([] if DRY else ["-ngl", "99"])
    if tool == "llama-server": c += ["--host", "127.0.0.1", "--port", str(PORT), "--parallel", "1"]
    if not nd: c += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"] + (["-md", files[1], "-ngld", "99"] if model == "gemma" and not DRY else [])
    return c


def device_of(txt): return sorted(set(re.findall(r"\b(ROCm0|Vulkan0)\b", txt)))


def start(name, k, ev, P, model, files, r, nd=False):
    if name in DEAD.get(model, {}): return
    if left() < 14: S["void"].append("time: %s %s round %d not run" % (model, name, r)); save(); return
    d = P[k]; lf = open("%s/srv_%s_%s_r%d.log" % (O, model, name, r), "w", encoding="utf-8", errors="replace"); t = time.time()
    p = subprocess.Popen(line(d, k, model, files, nd), stdout=lf, stderr=subprocess.STDOUT, env=env(d, k, **ev), cwd=d); ok = False
    while time.time() - t < 420 and p.poll() is None:
        try: ok = http("/health", t=5).get("status") == "ok"
        except Exception: ok = False  # noqa: BLE001
        if ok: break
        time.sleep(1)
    row = {"model": model, "arm": name, "round": r, "ok": ok, "load_s": round(time.time() - t, 1), "cells": {}}
    try:
        if ok:
            ask([{"role": "user", "content": cut(20, 8192) + "\n\nReply with one word."}], 1)   # the first long prompt after a start is never measured
            row["cells"]["d0"] = ask([{"role": "user", "content": P0(r)}], 256); row["cells"]["d16k"] = ask([{"role": "user", "content": P16(r)}], 192)
    except Exception as x: row["ok"] = False; row["error"] = repr(x)[:300]  # noqa: BLE001
    p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
    lf.close(); txt = open(lf.name, encoding="utf-8", errors="replace").read(); row["devices"] = device_of(txt); want = "ROCm0" if k == "HIP" else "Vulkan0"
    if not DRY and row["devices"] != [want]: row["ok"] = False; S["void"].append("%s %s ran on %s" % (model, name, row["devices"]))
    if not row["ok"]: DEAD.setdefault(model, {})[name] = row.get("error") or "no server (rc %s)" % p.returncode; row["tail"] = txt[-1500:]
    S["speed"].append(row); save(); log(model, name, "round", r, " ".join("%s %.1f tok/s %.2f ms/round (%d/%d)" % (c, v["tps"], v["ms"], v["da"], v["dn"]) for c, v in row["cells"].items()), "" if row["ok"] else "FAILED " + str(DEAD[model][name]))


def speed(P, model, files):
    for r in range(a.rounds):
        for n, k, ev in ARMS[r % len(ARMS):] + ARMS[:r % len(ARMS)]: start(n, k, ev, P, model, files, r)
        if r == 0: start("VK_nd", "VK", {}, P, model, files, 0, True); start("HIP_nd", "HIP", {}, P, model, files, 0, True)


# ---- kernel times. A group name means the same work on both backends.
def group_hip(n):
    s = n.lower()
    if "flash_attn" in s: return "attention"
    if "quantize_q8_1" in s or "convert" in s and "q8_1" in s: return "input conversion (q8_1)"
    if "topk" in s or "top_k" in s or "argsort" in s or "router" in s: return "router, top-k"
    if re.search(r"mul_mat(_vec)?(_q|_id)?.*(moe|_id)", s) or "moe" in s: return "expert products"
    if "mul_mat" in s or "mmvq" in s or "mmvf" in s or "tensile" in s or "cijk" in s or "hc_" in s: return "dense products"
    if "gated_delta" in s or "gdn" in s or "ssm" in s or "conv" in s: return "recurrent part"
    if "copy" in s or "cpy" in s or "get_rows" in s or "set_rows" in s: return "copies, rows"
    return "norms and small"


def group_vk(n):
    s = n.lower()
    if "flash_attn" in s: return "attention"
    if "top_k" in s or "topk" in s or "argsort" in s: return "router, top-k"
    if "mul_mat_id" in s or "moe" in s: return "expert products"
    if "mul_mat" in s: return "dense products"
    if "gated_delta" in s or "ssm" in s or "conv" in s: return "recurrent part"
    if s.split()[0] in ("cpy", "cont", "dup", "get_rows", "set_rows"): return "copies, rows"
    return "norms and small"


EV = re.compile(r'^\{"name":"(.*?)","ph":"X","pid":(\d+),"tid":\d+,"ts":([\d.]+),"dur":([\d.]+),"args":\{"queue_id":\d+(?:,"grid":"([\dx]+)","block":"([\dx]+)")?')
def read_hip(f, eval_ms=None):
    """kernel events of the answer: the last eval_ms milliseconds of the trace (the answer time of the same run); without it, everything after the last prompt-sized product"""
    E = []
    for ln in open(f, encoding="utf-8", errors="replace"):
        m = EV.match(ln)
        if m and m[2] not in ("1024", "2048"): E.append((float(m[3]), float(m[4]), m[1], m[5] or "", m[6] or ""))
    E.sort(); big = [t + d for t, d, n, g, b in E if re.search(r"\bmul_mat_q\b|mul_mat_q<|mul_mat_q_", n) and "vec" not in n]; t0 = max(big) if big else 0.0
    if E and eval_ms: t0 = max(t + d for t, d, *_ in E) - 1000 * eval_ms
    E = [e for e in E if e[0] >= t0]
    if not E: return None
    grp, top, end, idle = collections.Counter(), collections.defaultdict(lambda: [0, 0.0]), E[0][0], 0.0
    for t, d, n, g, b in E:
        grp[group_hip(n)] += d; k = re.sub(r"\(.*", "", n)[:150] + " | " + g + " / " + b; top[k][0] += 1; top[k][1] += d
        idle += max(0.0, t - end) if t - end < 50000 else 0.0; end = max(end, t + d)
    return {"kernels": len(E), "sum_us": sum(e[1] for e in E), "idle_us": idle, "span_us": end - E[0][0], "groups": dict(grp), "top": sorted(([v[0], round(v[1], 1), k] for k, v in top.items()), key=lambda x: -x[1])[:70]}


def read_vk(f):
    """timing blocks of the answer: everything after the last block with a prompt-sized product (n >= 32 columns)"""
    B, cur = [], None
    for ln in open(f, encoding="utf-8", errors="replace"):
        if ln.startswith("Vulkan Timings:"): cur = []; B.append(cur); continue
        m = re.match(r"^(.*): (\d+) x ([\d.e+-]+) us = ([\d.e+-]+) us", ln)
        if m and cur is not None: cur.append((m[1], int(m[2]), float(m[4])))
        elif ln.startswith("Total time") or ln.startswith("----"): cur = cur if ln.startswith("----") else None
    wide = [i for i, b in enumerate(B) if any((n := re.search(r"MUL_MAT \S+ m=\d+ n=(\d+)", x[0])) and int(n[1]) >= 32 and "_VEC" not in x[0] for x in b)]; B = B[wide[-1] + 1:] if wide else B
    if not B: return None
    grp, top = collections.Counter(), collections.defaultdict(lambda: [0, 0.0])
    for b in B:
        for n, c, us in b: grp[group_vk(n)] += us; top[n[:170]][0] += c; top[n[:170]][1] += us
    return {"kernels": sum(v[0] for v in top.values()), "graphs": len(B), "sum_us": sum(grp.values()), "groups": dict(grp), "top": sorted(([v[0], round(v[1], 1), k] for k, v in top.items()), key=lambda x: -x[1])[:70]}


def prof(P, model, files):
    R = S["prof"].setdefault(model, {})
    for cell, text, n in (("d0", P0(0), 96), ("d16k", P16(0), 64)):
        pf = os.path.join(W, "prompt.txt"); open(pf, "w", encoding="utf-8", newline="\n").write(text)
        for k in ("VK", "HIP"):
            if left() < 5: S["void"].append("time: profile %s %s %s" % (model, cell, k)); continue
            for ng in ((False, True) if k == "HIP" else (False,)):   # second try with single launches, if the trace of recorded graphs has no kernels
                d = P[k]; tag = "%s_%s_%s%s" % (model, cell, k, "_ng" if ng else ""); tr = os.path.join(W, "trace_" + tag + ".json"); [os.remove(x) for x in glob.glob(tr[:-5] + "*")]
                ev = {"GGML_VK_PERF_LOGGER": "1"} if k == "VK" else dict({"GPU_CLR_PROFILE_OUTPUT": tr}, **({"GGML_CUDA_DISABLE_GRAPHS": "1"} if ng else {}))
                c = line(d, k, model, files, tool="llama-cli") + ["-f", pf, "-st", "-n", str(n), "--temp", "0", "--seed", "1", "--simple-io", "--no-display-prompt", "--reasoning", "off"]; ef = os.path.join(W, tag + ".txt"); t = time.time()
                try: rc = subprocess.run(c, stdin=subprocess.DEVNULL, stdout=open(ef, "w", encoding="utf-8"), stderr=subprocess.STDOUT, env=env(d, k, **ev), cwd=d, timeout=420).returncode
                except subprocess.TimeoutExpired: rc = "timeout"
                txt = open(ef, encoding="utf-8", errors="replace").read(); m = re.findall(r" eval time =\s*([\d.]+) ms /\s*(\d+) tokens", txt); q = re.findall(r"draft acceptance = [\d.]+ \(\s*(\d+) accepted /\s*(\d+) generated", txt)
                if DRY and a.dry_prof: shutil.copy(a.dry_prof + "/hip.json", tr[:-5] + "_1.json"); txt = open(a.dry_prof + "/vk.txt").read() if k == "VK" else txt; open(ef, "w").write(txt)
                f = (sorted(glob.glob(tr[:-5] + "*.json"), key=os.path.getsize) or [None])[-1]; x = read_vk(ef) if k == "VK" else (read_hip(f, None if DRY else float(m[-1][0]) if m else None) if f else None); tail = "" if x else txt[-800:]
                y = {"rc": rc, "seconds": round(time.time() - t, 1), "tokens": int(m[-1][1]) if m else None, "eval_ms": float(m[-1][0]) if m else None, "accepted": int(q[-1][0]) if q else 0, "trace_mb": round(os.path.getsize(f) / 1e6, 1) if f else None}
                y["rounds"] = max(1, (y["tokens"] or n) - 1 - y["accepted"])
                if x: x["groups_ms_per_round"] = {g: round(v / 1000 / y["rounds"], 3) for g, v in sorted(x["groups"].items(), key=lambda z: -z[1])}; x["kernel_ms_per_round"] = round(x["sum_us"] / 1000 / y["rounds"], 3); x["kernels_per_round"] = round(x["kernels"] / y["rounds"], 1); y.update(x)
                else: y["tail"] = tail
                R[cell + " " + k + ("_ng" if ng else "")] = y; save(); log("PROF", tag, {z: y.get(z) for z in ("rc", "rounds", "kernel_ms_per_round", "kernels_per_round", "groups_ms_per_round")})
                [os.remove(z) for z in glob.glob(tr[:-5] + "*") + [ef]]
                if x or k == "VK": break
            if not any(R.get("%s %s%s" % (cell, k, s), {}).get("kernels") for s in ("", "_ng")): S["void"].append("profile %s %s %s has no kernel times" % (model, cell, k))


def judge(s=None):
    s = s or S; V = {"system": s["system"], "cells": {}, "Q2": {}, "Q3": {}}; T = ["# Row 413: ROCm against Vulkan, one verify round, %s, published r14.2" % s["system"], "", "ms per verify round, median of the rounds (tok/s in brackets)", "", "| model | cell | Vulkan | ROCm | ROCm / Vulkan | repeats VK, HIP | graphs off | direct dispatch | no drafter VK, HIP |", "|---|---|---|---|---|---|---|---|---|"]; rows = s["speed"]
    med = lambda m, n, c, k="ms": (st.median(v) if (v := [r["cells"][c][k] for r in rows if r["model"] == m and r["arm"] == n and c in r["cells"]]) else None)  # noqa: E731
    for m in sorted({r["model"] for r in rows}):
        for c in ("d0", "d16k"):
            v, h, va, ha = (med(m, n, c) for n in ("VK", "HIP", "VK_aa", "HIP_aa"))
            if not all((v, h, va, ha)): V["cells"][m + " " + c] = {"state": "MISSING"}; continue
            aa = (va / v - 1, ha / h - 1); base = (h + ha) / 2; x = {"vk": round((v + va) / 2, 2), "hip": round(base, 2), "ratio": round(base / ((v + va) / 2), 4), "aa": [round(z, 4) for z in aa], "state": "OK" if max(map(abs, aa)) <= 0.02 else "NOISY"}
            for n in dict.fromkeys(["HIP_ng", "HIP_dd"] + SW): x[n] = round(z / base, 4) if (z := med(m, n, c)) else None
            nd = [med(m, n, c) for n in ("VK_nd", "HIP_nd")]; x["no_drafter"] = nd; V["cells"][m + " " + c] = x; f = lambda n: "%.1f" % (med(m, n, c, "tps") or 0)  # noqa: E731
            T.append("| %s | %s | %.2f (%s) | %.2f (%s) | %.3f %s| %+.1f%%, %+.1f%% | %s | %s | %s |" % (m, c, x["vk"], f("VK"), x["hip"], f("HIP"), x["ratio"], "" if x["state"] == "OK" else "NOISY ", 100 * aa[0], 100 * aa[1], x["HIP_ng"], x["HIP_dd"], ", ".join("%.2f" % z if z else "-" for z in nd)))
    C = {k: x for k, x in V["cells"].items() if x["state"] == "OK"}; V["Q1"] = {k: x["ratio"] for k, x in C.items() if x["ratio"] >= 1.03}; q1 = "GAP in " + ", ".join("%s %+.1f%%" % (k, 100 * (z - 1)) for k, z in V["Q1"].items()) if V["Q1"] else ("NO GAP on this system" if C else "UNDECIDED, no counted cell")
    H = {(r["model"], r["round"], c): v["md5"] for r in rows if r["arm"] == "HIP" for c, v in r["cells"].items()}; same = lambda n: [H.get((r["model"], r["round"], c)) == v["md5"] for r in rows if r["arm"] == n for c, v in r["cells"].items()]  # noqa: E731
    for n in SW:
        g = {m: [x[n] for k, x in C.items() if k.startswith(m + " ") and x.get(n)] for m in sorted({r["model"] for r in rows})}; allv = [z for v in g.values() for z in v]; e = same(n)
        if not any(r["arm"] == n for r in rows): continue
        dead = [r for r in rows if r["arm"] == n and not r["ok"]]; ok = bool(allv) and all(v and min(v) <= 0.97 for v in g.values()) and max(allv) <= 1.01 and not dead and e and sum(e) >= 0.8 * len(e)
        V["Q2"][n] = {"verdict": "PASS" if ok else "FAIL", "ratios": g, "same text": "%d of %d" % (sum(e), len(e)), "failed starts": len(dead), "control HIP_aa same text": "%d of %d" % (sum(same("HIP_aa")), len(same("HIP_aa")))}
    T += ["", "**Q1: %s**" % q1, "", "**Q2: %s**" % json.dumps(V["Q2"]), ""]
    for m, R in s["prof"].items():
        for c in ("d0", "d16k"):
            v = R.get(c + " VK", {}); h = R.get(c + " HIP", {}); h = h if h.get("kernels") else R.get(c + " HIP_ng", {}); w = V["cells"].get(m + " " + c, {})
            if not (v.get("kernels") and h.get("kernels")): continue
            gv, gh = v["groups_ms_per_round"], h["groups_ms_per_round"]; D = {g: gh.get(g, 0) - gv.get(g, 0) for g in sorted(set(gv) | set(gh))}; T += ["Kernel time per round, %s %s (ms): " % (m, c), "", "| group | Vulkan | ROCm | difference |", "|---|---|---|---|"] + ["| %s | %.2f | %.2f | %+.2f |" % (g, gv.get(g, 0), gh.get(g, 0), z) for g, z in sorted(D.items(), key=lambda z: -z[1])]
            if w.get("vk"):
                iv, ih = w["vk"] - v["kernel_ms_per_round"], w["hip"] - h["kernel_ms_per_round"]; D["waiting and CPU"] = ih - iv; tot = w["hip"] - w["vk"]; g = max(D, key=D.get); T.append("| waiting and CPU (round minus kernels) | %.2f | %.2f | %+.2f |" % (iv, ih, ih - iv)); T.append("| whole round | %.2f | %.2f | %+.2f |" % (w["vk"], w["hip"], tot))
                V["Q3"][m + " " + c] = {"gap_ms": round(tot, 2), "largest": g, "ms": round(D[g], 2), "verdict": "no gap" if tot <= 0.03 * w["vk"] else "NAMED: " + g if D[g] >= tot / 2 else "SPREAD"}
            T += ["", "launches per round: Vulkan %s, ROCm %s" % (v["kernels_per_round"], h["kernels_per_round"]), ""]
    T += ["**Q3: %s**" % json.dumps(V["Q3"]), "", "void: " + json.dumps(s["void"])]; V["Q1 text"] = q1; json.dump(V, open(O + "/verdict.json", "w"), indent=1); open(O + "/SUMMARY.md", "w", encoding="utf-8").write("\n".join(T) + "\n"); log("VERDICT", q1, json.dumps(V["Q2"]), json.dumps(V["Q3"])); return V


def main():
    ph = a.phases.split(",")
    try:
        P = packs()
        for m in a.models.split(","):
            F = [a.dry_model] if DRY else [fetch(*x) for x in FL[m]]; "prof" in ph and prof(P, m, F); "speed" in ph and speed(P, m, F)
            for x in ([] if DRY else F): os.remove(x)
    except Exception: S["void"].append(traceback.format_exc()[-1200:]); log(S["void"][-1])  # noqa: BLE001
    save(); judge(); return 0 if S["speed"] or S["prof"] else 3


if __name__ == "__main__": sys.exit(main())
