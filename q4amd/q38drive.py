#!/usr/bin/env python3
"""q38drive.py --work W --bins orocm,ovk,urocm,uvk [--built-dir D]: Qwen3.8-27B + Qwen3.8-Flash-Next on one gfx1151 host.

One process per job: downloads (27B first, Flash-Next in the background while the 27B arms run), release bins,
then llama-server arms via q4run.do_server. Rows: W/out/rows_q38.jsonl; text log W/out/drive.txt.
Each arm: warmup, 3 x (~4k-token prompt, 256 decoded tokens, temp 0, ignore_eos, cache off), then 4 greedy md5 prompts x 128 tokens.
A/A: the prebuilt ROCm MTP-off arm runs 3 times (start, middle, end of each model). Probes observe; nothing judges here.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4run  # noqa: E402

IS_WIN = os.name == "nt"
OT = "b12966-mix-e49c75f"
R27 = "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/"
RFN = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/f5d175de2cf7f720d45d6064019a81fcf056e986/"
Q27 = [("Qwen3.8-27B-UD-Q4_K_XL.gguf", 17659407264)]
FNQ = {
    "UD-Q4_K_XL": [("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000%d-of-00004.gguf" % i, s) for i, s in
                   ((1, 10946618), (2, 49720539552), (3, 32803030176), (4, 28800138432))],
    "UD-Q2_K_XL": [("UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-0000%d-of-00004.gguf" % i, s) for i, s in
                   ((1, 10946618), (2, 49732486272), (3, 1037181344), (4, 28800138432))],
}
FNMTP = ("mtp-Qwen3.8-Flash-Next-Q8_0.gguf", 4137429120)
if IS_WIN:
    BINURL = {"orocm": "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-rocm-gfx1151.zip" % (OT, OT),
              "ovk": "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-vulkan.zip" % (OT, OT),
              "urocm": "https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-win-rocm-10.0-x64.zip",
              "uvk": "https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-win-vulkan-x64.zip"}
else:
    BINURL = {"orocm": "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-linux-x64-rocm-gfx1151.tar.gz" % (OT, OT),
              "ovk": "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-linux-x64-vulkan.tar.gz" % (OT, OT),
              "urocm": "https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-ubuntu-rocm-10.0-x64.tar.gz",
              "uvk": "https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-ubuntu-vulkan-x64.tar.gz"}

LOGF = None


def log(*a):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), " ".join(str(x) for x in a))
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch(url, dest, want=None):
    t0 = time.time()
    err = ""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(14):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if want and have == want:
            break
        if want and have > want:
            os.remove(dest)
            have = 0
        req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:
                    have = 0
                with open(dest, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 16 << 20)
            if want is None or os.path.getsize(dest) == want:
                break
            err = "short %d of %s" % (os.path.getsize(dest), want)
        except Exception as ex:  # noqa: BLE001
            err = repr(ex)[:200]
        time.sleep(min(60, 5 * (attempt + 1)))
    got = os.path.getsize(dest) if os.path.exists(dest) else -1
    ok = want is None or got == want
    log("download", "ok" if ok else "FAILED", os.path.basename(dest), got, "%.0f s" % (time.time() - t0), "" if ok else err)
    return ok


def fetch_many(base, files, mdir):
    res = []
    th = [threading.Thread(target=lambda f=f: res.append(fetch(base + f[0], os.path.join(mdir, os.path.basename(f[0])), f[1])))
          for f in files]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return len(res) == len(files) and all(res)


def get_bin(name, W):
    url = BINURL[name]
    d = os.path.join(W, "bins", name)
    arc = d + (".zip" if url.endswith(".zip") else ".tgz")
    if not fetch(url, arc):
        return None
    try:
        if arc.endswith(".zip"):
            with zipfile.ZipFile(arc) as z:
                z.extractall(d)
        else:
            with tarfile.open(arc) as t:
                t.extractall(d)
    except Exception as ex:  # noqa: BLE001
        log("bin", name, "unpack failed", repr(ex))
        return None
    exe = "llama-server.exe" if IS_WIN else "llama-server"
    for root, _, fs in os.walk(d):
        if exe in fs:
            return root
    log("bin", name, "no llama-server in", url)
    return None


def version(d):
    try:
        r = subprocess.run([q4run.exe_path(d, "llama-server"), "--version"], env=q4run.make_env(d, {}), capture_output=True, timeout=120, cwd=d)
        v = [l for l in (r.stdout + r.stderr).decode("utf-8", "replace").splitlines() if "version" in l.lower() or "built" in l.lower()]
        r2 = subprocess.run([q4run.exe_path(d, "llama-server"), "--list-devices"], env=q4run.make_env(d, {}), capture_output=True, timeout=120, cwd=d)
        dv = [l.strip() for l in (r2.stdout + r2.stderr).decode("utf-8", "replace").splitlines() if "MiB" in l]
        return " | ".join(v[:2] + dv[:3])
    except Exception as ex:  # noqa: BLE001
        return "version failed %r" % (ex,)


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--bins", default="orocm,ovk,urocm,uvk")
    ap.add_argument("--built-dir", default="", help="dir with built bins")
    ap.add_argument("--wiki", required=True)
    ap.add_argument("--test-model", default="", help="local harness test: skip downloads, every bin name -> --test-bin")
    ap.add_argument("--test-bin", default="")
    ap.add_argument("--chunk", type=int, default=20000, help="prompt chars per bench request (~4k tokens)")
    ap.add_argument("--n-predict", type=int, default=256)
    ns = ap.parse_args()
    W = ns.work
    out = os.path.join(W, "out")
    mdir = os.path.join(W, "models")
    os.makedirs(out, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)
    LOGF = os.path.join(out, "drive.txt")
    rows = os.path.join(out, "rows_q38.jsonl")
    du = shutil.disk_usage(W)
    log("host", os.environ.get("RUNNER_NAME", "?"), "free disk %.1f GB" % (du.free / 1e9), "cpus", os.cpu_count())
    if not IS_WIN:
        log(subprocess.run(["free", "-m"], capture_output=True, text=True).stdout.replace("\n", " ; "))
    # quant choice by disk: 27B + Flash Q4_K_XL + MTP sidecar + 30 GB margin
    need_q4 = (17.66 + 111.33 + 4.14 + 30) * 1e9
    fnq = "UD-Q4_K_XL" if du.free >= need_q4 else "UD-Q2_K_XL"
    log("flash-next quant", fnq, "(disk rule: need %.0f GB for Q4_K_XL)" % (need_q4 / 1e9))
    # downloads: bins + 27B now, Flash-Next in the background
    bins = {}
    if ns.test_model:
        bins = {b: ns.test_bin for b in ("orocm", "ovk", "uvk")}
        ns.bins = ""
    for b in [x for x in ns.bins.split(",") if x]:
        d = get_bin(b, W)
        if d:
            bins[b] = d
    if ns.built_dir and os.path.isdir(ns.built_dir):
        for n in sorted(os.listdir(ns.built_dir)):
            d = os.path.join(ns.built_dir, n)
            if os.path.exists(q4run.exe_path(d, "llama-server")):
                bins[n] = d
    for b, d in bins.items():
        log("bin", b, d, version(d))
    fn_state = {"ok": None, "quant": fnq}

    def fn_dl(q):
        ok = fetch_many(RFN, FNQ[q] + [FNMTP], mdir)
        fn_state["ok"] = ok
    t_fn = threading.Thread(target=fn_dl, args=(fnq,))
    if ns.test_model:
        globals()["Q27"] = [(ns.test_model, 0)]
        t_fn = threading.Thread(target=lambda: fn_state.update(ok=False))
        ok27 = True
    else:
        ok27 = fetch_many(R27, Q27, mdir)
    t_fn.start()
    wiki = open(ns.wiki, "r", encoding="utf-8", errors="replace").read()
    up = "urocm" if "urocm" in bins else "uvk"
    port = [18300]

    def arm(model, name, b, args, extra_env=None, group=""):
        if b not in bins:
            row = {"model": model, "name": name, "bin": b, "error": "no bin"}
        else:
            reqs = [{"prompt": "Hello, my name is", "n_predict": 16, "temperature": 0, "cache_prompt": False, "tag": "warmup"}]
            for k in range(3):
                off = 20000 + k * 40000
                reqs.append({"prompt": "[%s %d]\n" % (name, k) + wiki[off:off + ns.chunk] + "\n\nContinue the article:", "n_predict": ns.n_predict,
                             "temperature": 0, "ignore_eos": True, "cache_prompt": False, "tag": "bench%d" % k})
            for k, q in enumerate(["Explain how a hash map works.", "Write a Python function that merges two sorted lists.",
                                   "The capital of France is", "Translate to German: The weather is nice today and we go for a walk."]):
                reqs.append({"prompt": q, "n_predict": 128 if not ns.test_model else 8, "temperature": 0, "cache_prompt": False, "tag": "md5_%d" % k})
            a = {"args": args, "requests": reqs, "health_timeout": 2400, "request_timeout": 1500,
                 "count": ["draft acceptance", "out of memory", "GGML_ASSERT"]}
            port[0] += 1
            logf = os.path.join(out, "logs", "%s_%s.log" % (model, name))
            os.makedirs(os.path.dirname(logf), exist_ok=True)
            t0 = time.time()
            try:
                row = q4run.do_server(a, bins[b], q4run.make_env(bins[b], extra_env or {}), logf, port[0])
            except Exception as ex:  # noqa: BLE001
                row = {"error": "harness %r" % (ex,)}
            row.update({"model": model, "name": name, "bin": b, "args": args, "env": extra_env, "group": group, "elapsed_s": round(time.time() - t0)})
            bench = [r for r in row.get("requests", []) if str(r.get("tag", "")).startswith("bench")]
            tg = [(r.get("timings") or {}).get("predicted_per_second") for r in bench]
            pp = [(r.get("timings") or {}).get("prompt_per_second") for r in bench]
            dn = sum((r.get("timings") or {}).get("draft_n") or 0 for r in bench)
            da = sum((r.get("timings") or {}).get("draft_n_accepted") or 0 for r in bench)
            tgv = [x for x in tg if x]
            ppv = [x for x in pp if x]
            row["summary"] = {"tg_med": round(statistics.median(tgv), 2) if tgv else None, "tg_range": [round(min(tgv), 2), round(max(tgv), 2)] if tgv else None,
                              "pp_med": round(statistics.median(ppv), 1) if ppv else None, "pp_range": [round(min(ppv), 1), round(max(ppv), 1)] if ppv else None,
                              "accept": round(da / dn, 3) if dn else None,
                              "md5": [r.get("md5") for r in row.get("requests", []) if str(r.get("tag", "")).startswith("md5")],
                              "uniq4_bench": [r.get("uniq4") for r in bench], "n_ok": sum(1 for r in row.get("requests", []) if r.get("status") == 200),
                              "healthy": row.get("healthy"), "crashed": row.get("crashed"), "rc": row.get("rc")}
        with open(rows, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        log("ARM", model, name, b, json.dumps(row.get("summary") or {"error": row.get("error")}))
        return row

    def run_model(model, mpath, mtp_args, extra_fn=False):
        base = ["-m", mpath, "-c", "32768", "-fa", "on", "-np", "1", "--jinja"]

        def m(n):
            return [] if not n else mtp_args + ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)]
        res = {}
        first = arm(model, "orocm_m0_aa1", "orocm", base, group="aa")
        res["orocm_m0"] = first
        if not first.get("healthy"):
            return first
        for b in ("orocm", "ovk"):
            for n in (1, 2):
                res["%s_m%d" % (b, n)] = arm(model, "%s_m%d" % (b, n), b, base + m(n))
        res["ovk_m0"] = arm(model, "ovk_m0", "ovk", base)
        arm(model, "orocm_m0_aa2", "orocm", base, group="aa")
        arm(model, "%s_m0" % up, up, base)
        arm(model, "%s_m2" % up, up, base + m(2))
        # best prebuilt arm by decode median -> ub 2048 and KV q8_0 variants
        best = max(((k, v) for k, v in res.items() if (v.get("summary") or {}).get("tg_med")), key=lambda kv: kv[1]["summary"]["tg_med"], default=None)
        if best:
            bk = best[0]
            b, n = bk.split("_m")
            log("best prebuilt arm", model, bk, best[1]["summary"]["tg_med"])
            arm(model, "%s_ub2048" % bk, b, base + ["-ub", "2048", "-b", "2048"] + m(int(n)), group="best")
            arm(model, "%s_kvq8" % bk, b, base + ["-ctk", "q8_0", "-ctv", "q8_0"] + m(int(n)), group="best")
        if extra_fn:
            arm(model, "orocm_cache_m1", "orocm", base + ["--load-mode", "none", "--moe-cache-mib", "auto"] + m(1))
        arm(model, "orocm_m0_aa3", "orocm", base, group="aa")
        return first

    if ok27:
        run_model("q38", ns.test_model or os.path.join(mdir, Q27[0][0]), [])
    else:
        log("27B download failed: no 27B arms")
    t_fn.join()
    fpath = os.path.join(mdir, os.path.basename(FNQ[fn_state["quant"]][0][0]))
    mtp = ["-md", os.path.join(mdir, FNMTP[0])]
    if fn_state["ok"]:
        first = run_model("fn_" + fn_state["quant"], fpath, mtp, extra_fn=True)
        if not first.get("healthy") and fn_state["quant"] == "UD-Q4_K_XL":
            log("Flash-Next UD-Q4_K_XL did not load: falling back to UD-Q2_K_XL (deleting Q4_K_XL shards first)")
            for f, _ in FNQ["UD-Q4_K_XL"]:
                try:
                    os.remove(os.path.join(mdir, os.path.basename(f)))
                except OSError:
                    pass
            if fetch_many(RFN, FNQ["UD-Q2_K_XL"], mdir):
                run_model("fn_UD-Q2_K_XL", os.path.join(mdir, os.path.basename(FNQ["UD-Q2_K_XL"][0][0])), mtp, extra_fn=True)
    else:
        log("Flash-Next download failed: no Flash-Next arms")
    log("DONE")


if __name__ == "__main__":
    main()
