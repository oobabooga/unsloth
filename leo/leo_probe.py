#!/usr/bin/env python3
"""leo_probe.py: observe llama.cpp base vs head trees on one gfx1151 host. Observes only; leo_judge.py judges.

  dl     --dest DIR                         Qwen3.6-35B-A3B UD-Q4_K_XL (pinned revision), size checked
  tbo    --bin NAME=DIR ... --ops A,B --out DIR
         test-backend-ops test -b ROCm0 -o OP per bin: counts and the ids of every FAIL line
  serve  --bin NAME=DIR ... --model GGUF --text wiki.test.raw --plan correct|timing --out DIR [--reps N]
         llama-server per arm, 3 different ~4k-token prompts + 128 greedy tokens each (/completion, cache_prompt off):
         md5 of each generated text, prompt / decode tok/s, n_ubatch, MoE cache stats at shutdown, error lines.
         After the arms: a base arm with -ub N for every (group, N) a head chose that base did not (md5 under equal ubatch).
Rows: OUT/rows.jsonl (one JSON per arm). Every text file is read and written as UTF-8.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

IS_WIN = os.name == "nt"
# Qwen4-35B-A3B (pre-tokenizer 'qwen4') does not load on this pin set (r1: "unknown pre-tokenizer type: 'qwen4'" on base and heads),
# so the MoE model is Qwen3.6-35B-A3B UD-Q4_K_XL (same 35B-A3B MoE shape, supported by the pin set), public, pinned revision
REV = "a483e9e6cbd595906af30beda3187c2663a1118c"
HF = "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/%s/" % REV
FILES = [("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", 22360456160)]
COMMON = ["-fa", "on", "-c", "16384", "-np", "1"]
CMOE = ["-cmoe", "--moe-cache-mib", "8192"]
PF1 = {"GGML_SCHED_PREFETCH_EXPERTS": "1"}


def log(*a):
    print("[leo]", *a, flush=True)


def exe(bindir, name):
    return os.path.join(bindir, name + (".exe" if IS_WIN else ""))


def env_for(bindir, extra):
    e = dict(os.environ)
    if IS_WIN:
        e["PATH"] = bindir + ";" + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = bindir + ":" + e.get("LD_LIBRARY_PATH", "")
    for k in ("GGML_SCHED_PREFETCH_EXPERTS", "GGML_CUDA_COPY_BATCH"):
        e.pop(k, None)
    for k, v in (extra or {}).items():
        e[k] = str(v)
    return e


# ---------------------------------------------------------------- dl
def fetch(url, dest, size):
    t0 = time.time()
    err = ""
    for attempt in range(8):
        try:
            got = os.path.getsize(dest) if os.path.exists(dest) else 0
            if got == size:
                break
            req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % got} if got else {})
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "ab" if got else "wb") as f:
                shutil.copyfileobj(r, f, 16 << 20)
        except Exception as ex:  # noqa: BLE001
            err = repr(ex)[:300]
            time.sleep(15 * (attempt + 1))
    got = os.path.getsize(dest) if os.path.exists(dest) else -1
    return {"file": os.path.basename(dest), "size": got, "want": size, "ok": got == size, "s": round(time.time() - t0), "err": err}


def cmd_dl(ns):
    os.makedirs(ns.dest, exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=1) as ex:
        res = list(ex.map(lambda f: fetch(HF + f[0], os.path.join(ns.dest, f[0]), f[1]), FILES))
    with open(os.path.join(ns.dest, "dl.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    log("dl", json.dumps(res))
    return 0 if all(r["ok"] for r in res) else 1


# ---------------------------------------------------------------- tbo
LINE = re.compile(r"^\s*([A-Z_0-9]+\(.*\)):\s.*?\b(OK|FAIL|not supported)\b")


def cmd_tbo(ns):
    os.makedirs(ns.out, exist_ok=True)
    bins = dict(b.split("=", 1) for b in ns.bin)
    rows = []
    for name, d in bins.items():
        for op in ns.ops.split(","):
            logf = os.path.join(ns.out, "tbo_%s_%s.log" % (name, op))
            t0 = time.time()
            argv = [exe(d, "test-backend-ops"), "test", "-b", "ROCm0", "-o", op]
            try:
                p = subprocess.run(argv, env=env_for(d, {}), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=ns.timeout)
                rc, txt = p.returncode, p.stdout.decode("utf-8", "replace")
            except subprocess.TimeoutExpired as e:
                rc, txt = "timeout", (e.stdout or b"").decode("utf-8", "replace")
            txt = re.sub(r"\x1b\[[0-9;]*m", "", txt)
            with open(logf, "w", encoding="utf-8") as f:
                f.write("$ " + " ".join(argv) + "\n" + txt)
            st = {"OK": 0, "FAIL": 0, "not supported": 0}
            fails = []
            for line in txt.splitlines():
                m = LINE.match(line)
                if m:
                    st[m.group(2)] += 1
                    if m.group(2) == "FAIL":
                        fails.append(m.group(1))
            summ = [l.strip() for l in txt.splitlines() if re.search(r"tests passed|Backend ROCm0|^\s*Backend \d+/\d+", l)][-4:]
            row = {"bin": name, "op": op, "rc": rc, "s": round(time.time() - t0, 1), "ok": st["OK"], "fail": st["FAIL"],
                   "unsupported": st["not supported"], "fail_ids": fails, "summary": summ,
                   "tail": "\n".join(txt.splitlines()[-8:]) if (rc != 0 and not fails) else ""}
            rows.append(row)
            with open(os.path.join(ns.out, "tbo.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log("tbo", name, op, "rc", rc, "ok", st["OK"], "fail", st["FAIL"], "unsup", st["not supported"], "%.0fs" % (time.time() - t0))
    return 0


# ---------------------------------------------------------------- serve
def prompts(text_path):
    with open(text_path, "r", encoding="utf-8", errors="replace") as f:
        t = f.read()
    out = []
    for off in (1000, 100000, 200000):
        s = t[off:off + 18000]
        s = s[s.find("\n") + 1:]
        out.append(s)
    return out


def http(url, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8", "replace") or "{}")


PATS = {
    "grow": re.compile(r"MoE model, n_ubatch = (\d+) fits"),
    "ub_ctx": re.compile(r"llama_context: n_ubatch\s+=\s+(\d+)"),
    "n_ctx": re.compile(r"llama_context: n_ctx\s+=\s+(\d+)"),
}
KEEP = [r"llama_moe_cache", r"MoE cache", r"compute buffer size", r"model buffer size", r"KV buffer size", r"n_ubatch", r"n_batch",
        r"using device", r"MiB free", r"common_fit", r"common_params_fit", r"ROCm0", r"total VRAM|ggml_cuda_init|Device 0",
        r"out of memory|hipError|HIP error|CUDA error|GGML_ASSERT|Segmentation|abort|exception"]
ERR = re.compile(r"out of memory|hipError|HIP error|CUDA error|GGML_ASSERT|Segmentation fault|terminate called|exception", re.I)


def stop(p):
    graceful = False
    try:
        if IS_WIN:
            p.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            p.send_signal(signal.SIGTERM)
        p.wait(timeout=90)
        graceful = True
    except Exception:  # noqa: BLE001
        p.kill()
        try:
            p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            pass
    return graceful


def run_arm(arm, bins, model, ptexts, out, port, rep):
    d = bins[arm["bin"]]
    argv = [exe(d, "llama-server"), "-m", model] + arm["args"] + ["--host", "127.0.0.1", "--port", str(port)]
    logf = os.path.join(out, "logs", "%s_r%d.log" % (arm["name"], rep))
    t0 = time.time()
    row = {"name": arm["name"], "group": arm["group"], "bin": arm["bin"], "rep": rep, "args": arm["args"], "env": arm.get("env") or {},
           "bindir": d, "healthy": False, "crashed": False, "prompts": []}
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if IS_WIN else {}
    with open(logf, "w", encoding="utf-8", errors="replace") as lf:
        lf.write("$ %s %s\n" % (" ".join("%s=%s" % kv for kv in (arm.get("env") or {}).items()), " ".join(argv)))
        lf.flush()
        p = subprocess.Popen(argv, env=env_for(d, arm.get("env")), stdout=lf, stderr=subprocess.STDOUT, **kw)
        base = "http://127.0.0.1:%d" % port
        while time.time() < t0 + 1800 and p.poll() is None:
            try:
                if http(base + "/health", timeout=5)[0] == 200:
                    row["healthy"] = True
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2)
        row["load_s"] = round(time.time() - t0, 1)
        if row["healthy"]:
            for i, pt in enumerate(ptexts):
                r = {"i": i}
                t1 = time.time()
                try:
                    _, js = http(base + "/completion", {"prompt": pt, "n_predict": 128, "temperature": 0.0, "top_k": 1, "seed": 0,
                                                       "cache_prompt": False, "ignore_eos": True, "stream": False})
                    txt = js.get("content") or ""
                    tm = js.get("timings") or {}
                    r.update({"md5": hashlib.md5(txt.encode("utf-8")).hexdigest(), "n_prompt": tm.get("prompt_n"),
                              "n_pred": tm.get("predicted_n"), "pps": tm.get("prompt_per_second"), "tps": tm.get("predicted_per_second"),
                              "head": txt[:80]})
                except Exception as ex:  # noqa: BLE001
                    r["error"] = repr(ex)[:300]
                r["wall_s"] = round(time.time() - t1, 2)
                row["prompts"].append(r)
                if p.poll() is not None:
                    break
        if p.poll() is None:
            row["graceful_stop"] = stop(p)
        else:
            row["crashed"] = True
        row["rc"] = p.returncode
    with open(logf, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    for k, pat in PATS.items():
        m = pat.findall(txt)
        row[k] = int(m[-1]) if m else None
    row["n_ubatch"] = row["grow"] or row["ub_ctx"] or (int(arm["args"][arm["args"].index("-ub") + 1]) if "-ub" in arm["args"] else None)
    row["batched_calls"] = [l.strip() for l in txt.splitlines() if "batched calls" in l][-1:]
    row["moe"] = [l.strip()[:300] for l in txt.splitlines() if "llama_moe_cache" in l or "MoE cache" in l][-30:]
    row["key"] = [l.strip()[:300] for l in txt.splitlines() if any(re.search(k, l) for k in KEEP)][-60:]
    row["errors"] = [l.strip()[:300] for l in txt.splitlines() if ERR.search(l)][-20:]
    row["wall_s"] = round(time.time() - t0, 1)
    return row


def plan(kind, have):
    A = []
    if kind == "correct":
        for g, env in (("A_pf1", PF1), ("A_pf0", {})):
            for b in ("base", "p345", "pall", "p321"):
                A.append({"name": "%s_%s" % (g, b), "group": g, "bin": b, "args": COMMON + CMOE, "env": env})
        A.append({"name": "A_pf1_p345_kill", "group": "A_pf1_kill", "bin": "p345", "args": COMMON + CMOE,
                  "env": dict(PF1, GGML_CUDA_COPY_BATCH="0")})
        A.append({"name": "A_pf1_pall_fitu0", "group": "A_pf1_fitu0", "bin": "pall", "args": COMMON + CMOE + ["-fitu", "off"], "env": PF1})
        for g, extra in (("B_fit", ["--fit", "on"]), ("B_cmoe", ["-cmoe"])):
            for b in ("base", "pall", "p321"):
                A.append({"name": "%s_%s" % (g, b), "group": g, "bin": b, "args": COMMON + extra + ["-lv", "4"], "env": {}})
    elif kind == "timing":
        for g, env in (("A_pf1", PF1), ("A_pf0", {})):
            for b, lab in (("base", "base"), ("base", "baseAA"), ("p345", "p345"), ("pall", "pall")):
                A.append({"name": "%s_%s" % (g, lab), "group": g, "bin": b, "args": COMMON + CMOE, "env": env})
        A.append({"name": "A_pf1_p345_kill", "group": "A_pf1_kill", "bin": "p345", "args": COMMON + CMOE,
                  "env": dict(PF1, GGML_CUDA_COPY_BATCH="0")})
    return [a for a in A if a["bin"] in have]


def cmd_serve(ns):
    os.makedirs(os.path.join(ns.out, "logs"), exist_ok=True)
    bins = dict(b.split("=", 1) for b in ns.bin)
    pt = prompts(ns.text)
    arms = plan(ns.plan, bins)
    rows_f = os.path.join(ns.out, "rows.jsonl")
    deadline = time.time() + ns.budget_min * 60
    rows = []

    def emit(row):
        rows.append(row)
        with open(rows_f, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        log(row["name"], "r%d" % row["rep"], "healthy", row["healthy"], "crashed", row["crashed"], "rc", row.get("rc"), "ub", row["n_ubatch"],
            "md5", [p.get("md5", "ERR")[:8] for p in row["prompts"]], "pps", [round(p.get("pps") or 0) for p in row["prompts"]],
            "tps", [round(p.get("tps") or 0, 1) for p in row["prompts"]], "batched", row["batched_calls"], "err", row["errors"][:2])

    for rep in range(ns.reps):
        k = rep % max(1, len(arms))
        for a in arms[k:] + arms[:k]:
            if time.time() > deadline:
                log("budget reached, stopping")
                break
            emit(run_arm(a, bins, ns.model, pt, ns.out, ns.port, rep))
    # base with the ubatch a head chose, for an md5 compare under equal n_ubatch
    done = set()
    for r in list(rows):
        if r["bin"] == "base" or not r["healthy"] or r["n_ubatch"] in (None, 512) or time.time() > deadline:
            continue
        key = (r["group"], r["n_ubatch"])
        if key in done:
            continue
        done.add(key)
        src = next((a for a in arms if a["group"] == r["group"] and a["bin"] == "base"), None)
        if src is None and r["group"].startswith("A_pf1"):
            src = next((a for a in arms if a["group"] == "A_pf1" and a["bin"] == "base"), None)
        if src is None:
            continue
        a = dict(src, name="%s_base_ub%d" % (r["group"], r["n_ubatch"]), group=r["group"] + "_ub%d" % r["n_ubatch"],
                 args=src["args"] + ["-ub", str(r["n_ubatch"])])
        emit(run_arm(a, bins, ns.model, pt, ns.out, ns.port, 0))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("dl")
    a.add_argument("--dest", required=True)
    a = sp.add_parser("tbo")
    a.add_argument("--bin", action="append", default=[])
    a.add_argument("--ops", default="MUL_MAT_ID,MUL_MAT,GET_ROWS,CPY")
    a.add_argument("--out", required=True)
    a.add_argument("--timeout", type=int, default=2400)
    a = sp.add_parser("serve")
    a.add_argument("--bin", action="append", default=[])
    a.add_argument("--model", required=True)
    a.add_argument("--text", required=True)
    a.add_argument("--plan", choices=["correct", "timing"], required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--reps", type=int, default=1)
    a.add_argument("--port", type=int, default=18181)
    a.add_argument("--budget-min", type=int, default=300)
    ns = ap.parse_args()
    return {"dl": cmd_dl, "tbo": cmd_tbo, "serve": cmd_serve}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
