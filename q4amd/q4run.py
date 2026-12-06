#!/usr/bin/env python3
"""q4run.py: run a plan of llama.cpp arms on one host and append one JSON row per arm.

Kinds (plan JSON list, each {"kind", "name", "bin", ...}):
  bench   llama-bench <args> -o jsonl                      -> rows of avg_ts per test
  server  llama-server <args>; wait for /health; send the requests; stop by PID
          -> rc / crashed / healthy, the timings of each request, the log tail, the Windows crash event
  ppl     llama-perplexity <args>                         -> KLD / PPL lines
  cmd     <bin>/<exe> <args>                              -> rc + stdout/stderr tail (test-backend-ops etc.)
Bins: --bin NAME=DIR (DIR holds the executables and, on Linux, the shared libs).
Probes observe; nothing here judges. Every text file is read and written as UTF-8.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

IS_WIN = os.name == "nt"


def exe_path(bindir, name):
    return os.path.join(bindir, name + (".exe" if IS_WIN else ""))


def make_env(bindir, extra):
    e = dict(os.environ)
    if IS_WIN:
        e["PATH"] = bindir + ";" + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = bindir + ":" + e.get("LD_LIBRARY_PATH", "")
    for k, v in (extra or {}).items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = str(v)
    return e


def tail(text, n=60):
    lines = text.splitlines()
    return "\n".join(lines[-n:])


def grab(text, pats):
    out = []
    for line in text.splitlines():
        if any(re.search(p, line) for p in pats):
            out.append(line.strip()[:400])
    return out[-80:]


KEY_PATS = [r"compute buffer size", r"n_ctx\s*=", r"kv_cache: size", r"model buffer size", r"GGML_ASSERT", r"error",
            r"Error", r"failed", r"abort", r"exception", r"ggml_vulkan: \d", r"Device \d:", r"fus", r"draft", r"accept",
            r"warming up", r"n_seq_max", r"flash_attn", r"buffer size", r"ROCm\d", r"Vulkan\d", r"out of memory"]


def win_crash_events(since_epoch):
    """Application-log crash records (WER event 1000 / 1001) written since since_epoch: the faulting module + offset."""
    if not IS_WIN:
        return []
    mins = max(1, int((time.time() - since_epoch) / 60) + 2)
    ps = ("$t=(Get-Date).AddMinutes(-%d); Get-WinEvent -FilterHashtable @{LogName='Application'; StartTime=$t} -ErrorAction SilentlyContinue "
          "| Where-Object { $_.Id -eq 1000 -or $_.Id -eq 1001 -or $_.ProviderName -like '*Error Reporting*' } "
          "| Select-Object -First 6 | ForEach-Object { '----- ' + $_.Id + ' ' + $_.ProviderName; $_.Message }") % mins
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=60)
        txt = r.stdout.decode("utf-8", "replace")
        return [l.strip() for l in txt.splitlines() if l.strip()][:80]
    except Exception as ex:  # noqa: BLE001
        return ["event query failed: %r" % (ex,)]


def run_proc(argv, env, timeout, logf):
    t0 = time.time()
    with open(logf, "w", encoding="utf-8", errors="replace") as lf:
        try:
            p = subprocess.run(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            rc = p.returncode
            so = p.stdout.decode("utf-8", "replace")
            se = p.stderr.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as ex:
            rc = "timeout"
            so = (ex.stdout or b"").decode("utf-8", "replace")
            se = (ex.stderr or b"").decode("utf-8", "replace")
        lf.write("$ " + " ".join(argv) + "\n" + se + "\n----- stdout -----\n" + so)
    return rc, so, se, round(time.time() - t0, 1)


def do_bench(a, bindir, env, logf):
    argv = [exe_path(bindir, "llama-bench")] + a["args"] + ["-o", "jsonl"]
    rc, so, se, wall = run_proc(argv, env, a.get("timeout", 3600), logf)
    tests = []
    for line in so.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            tests.append({k: d.get(k) for k in ("n_prompt", "n_gen", "n_depth", "n_ubatch", "n_batch", "avg_ts", "stddev_ts",
                                                 "samples_ts", "flash_attn", "type_k", "type_v", "backends", "gpu_info", "build_commit")})
    return {"rc": rc, "wall_s": wall, "tests": tests, "key": grab(se, KEY_PATS), "tail": tail(se, 25) if rc != 0 or not tests else ""}


def http(url, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8", "replace") or "{}")


def do_server(a, bindir, env, logf, port):
    argv = [exe_path(bindir, "llama-server")] + a["args"] + ["--host", "127.0.0.1", "--port", str(port)]
    t0 = time.time()
    pre = None
    if a.get("ballast_pre_leave_mib") is not None:
        dll = os.path.join(bindir, "amdhip64_7.dll")
        if not os.path.exists(dll):
            dll = "amdhip64_7.dll"
        pre = subprocess.Popen([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hip_ballast.py"),
                                "--dll", dll, "--leave-mib", str(a["ballast_pre_leave_mib"])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        line = pre.stdout.readline().decode("utf-8", "replace").strip()
        try:
            pre_info = json.loads(line)
        except ValueError:
            pre_info = {"status": "FAILED", "line": line[:300]}
    bsrv = None
    if a.get("ballast_server"):
        # a second llama-server from the same build holding device memory (Vulkan-visible pressure, unlike a HIP ballast)
        bargv = [exe_path(bindir, "llama-server")] + a["ballast_server"] + ["--host", "127.0.0.1", "--port", str(port + 1)]
        blog = open(logf + ".ballast.txt", "w", encoding="utf-8", errors="replace")
        bsrv = subprocess.Popen(bargv, env=env, stdout=blog, stderr=subprocess.STDOUT)
        bok = False
        t_b = time.time()
        while time.time() - t_b < 900 and bsrv.poll() is None:
            try:
                if http("http://127.0.0.1:%d/health" % (port + 1), timeout=5)[0] == 200:
                    bok = True
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2)
        pre_info = {"status": "READY" if bok else "FAILED", "kind": "server", "rc": bsrv.poll()}
        pre = None
    lf = open(logf, "w", encoding="utf-8", errors="replace")
    lf.write("$ " + " ".join(argv) + "\n")
    lf.flush()
    p = subprocess.Popen(argv, env=env, stdout=lf, stderr=subprocess.STDOUT)
    row = {"pid": p.pid, "healthy": False, "crashed": False, "rc": None, "requests": []}
    if pre is not None or bsrv is not None:
        row["ballast_pre"] = pre_info
    deadline = t0 + a.get("health_timeout", 1500)
    base = "http://127.0.0.1:%d" % port
    while time.time() < deadline:
        if p.poll() is not None:
            break
        try:
            st, _ = http(base + "/health", timeout=5)
            if st == 200:
                row["healthy"] = True
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    row["load_s"] = round(time.time() - t0, 1)
    ballast = None
    if row["healthy"] and a.get("ballast_leave_mib") is not None:
        dll = os.path.join(bindir, "amdhip64_7.dll")
        if not os.path.exists(dll):
            dll = "amdhip64_7.dll"
        ballast = subprocess.Popen([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hip_ballast.py"),
                                    "--dll", dll, "--leave-mib", str(a["ballast_leave_mib"])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        line = ballast.stdout.readline().decode("utf-8", "replace").strip()
        try:
            row["ballast"] = json.loads(line)
        except ValueError:
            row["ballast"] = {"status": "FAILED", "line": line[:300]}
    history = []
    if row["healthy"]:
        reqs = a.get("requests", [])
        if a.get("multiturn"):
            mt = a["multiturn"]
            reqs = [dict(mt.get("params", {}), user=u) for u in mt["turns"]]
        if a.get("concurrent"):
            import concurrent.futures as cf

            def one(i_rq):
                i, rq = i_rq
                r = {"i": i}
                t1 = time.time()
                try:
                    st, js = http(base + "/v1/chat/completions", dict(rq), timeout=a.get("request_timeout", 1200))
                    ch = (js.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
                    r.update({"status": st, "timings": js.get("timings"), "n_chars": len(text), "head": text[:120], "text": text[:2000],
                              "finish": ch.get("finish_reason")})
                except Exception as ex:  # noqa: BLE001
                    r["error"] = repr(ex)[:300]
                r["wall_s"] = round(time.time() - t1, 2)
                return r
            with cf.ThreadPoolExecutor(max_workers=len(reqs)) as ex:
                row["requests"] = list(ex.map(one, list(enumerate(reqs))))
            reqs = []
        for i, rq in enumerate(reqs):
            body = dict(rq)
            if "user" in body:
                history.append({"role": "user", "content": body.pop("user")})
                body["messages"] = list(history)
            r = {"i": i}
            t1 = time.time()
            try:
                st, js = http(base + "/v1/chat/completions", body, timeout=a.get("request_timeout", 1200))
                r["status"] = st
                r["timings"] = js.get("timings")
                ch = (js.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
                r["n_chars"] = len(text)
                if a.get("multiturn"):
                    history.append({"role": "assistant", "content": msg.get("content") or ""})
                r["head"] = text[:120]
                r["text"] = text[:2000]
                r["finish"] = ch.get("finish_reason")
                r["usage"] = js.get("usage")
            except Exception as ex:  # noqa: BLE001
                r["error"] = repr(ex)[:300]
            r["wall_s"] = round(time.time() - t1, 2)
            row["requests"].append(r)
            if p.poll() is not None:
                break
    for bp in (ballast, pre, bsrv):
        if bp is not None:
            bp.kill()
            bp.wait(timeout=60)
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=60)
        row["stopped_by_us"] = True
    else:
        row["crashed"] = True
    row["rc"] = p.returncode
    if IS_WIN and isinstance(p.returncode, int) and p.returncode < 0:
        row["rc_hex"] = hex(p.returncode & 0xFFFFFFFF)
    elif isinstance(p.returncode, int):
        row["rc_hex"] = hex(p.returncode & 0xFFFFFFFF)
    lf.close()
    with open(logf, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    row["key"] = grab(txt, KEY_PATS)
    row["tail"] = tail(txt, 40)
    row["counts"] = {c: len(re.findall(c, txt)) for c in a.get("count", [])}
    if row["crashed"] or not row["healthy"]:
        time.sleep(3)
        row["win_events"] = win_crash_events(t0)
    row["wall_s"] = round(time.time() - t0, 1)
    return row


def do_ppl(a, bindir, env, logf):
    argv = [exe_path(bindir, "llama-perplexity")] + a["args"]
    rc, so, se, wall = run_proc(argv, env, a.get("timeout", 3600), logf)
    txt = se + "\n" + so
    keep = grab(txt, [r"Mean\s+KLD", r"Same top", r"Final estimate", r"Maximum KLD", r"99\.9%\s+KLD", r"Median\s+KLD",
                      r"RMS", r"error", r"failed", r"model buffer size"])
    return {"rc": rc, "wall_s": wall, "key": keep, "tail": tail(txt, 30) if rc != 0 else ""}


def do_cmd(a, bindir, env, logf):
    argv = [exe_path(bindir, a["exe"])] + a["args"]
    rc, so, se, wall = run_proc(argv, env, a.get("timeout", 3600), logf)
    txt = se + "\n" + so
    counts = {c: len(re.findall(c, txt)) for c in a.get("count", [])}
    return {"rc": rc, "wall_s": wall, "counts": counts, "key": grab(txt, a.get("grep", [r"FAIL", r"passed", r"OK", r"error"])),
            "tail": tail(txt, a.get("tail", 30))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--bin", action="append", default=[], help="NAME=DIR")
    ap.add_argument("--var", action="append", default=[], help="NAME=VALUE, substituted for {NAME} in args")
    ap.add_argument("--out", required=True, help="rows .jsonl (appended)")
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--only", default="", help="regex on arm names")
    ap.add_argument("--reps", type=int, default=1, help="repeat the whole plan, rotating the arm order")
    ap.add_argument("--rotate", type=int, default=0, help="start the plan at arm index ROTATE (mod len)")
    ap.add_argument("--binargs-file", default="", help="file of --bin=NAME=DIR lines")
    ap.add_argument("--vars-file", default="", help="file of NAME=VALUE lines")
    ns = ap.parse_args()
    if ns.binargs_file:
        with open(ns.binargs_file, "r", encoding="utf-8") as f:
            ns.bin += [l.strip()[len("--bin="):] for l in f if l.strip().startswith("--bin=")]
    if ns.vars_file:
        with open(ns.vars_file, "r", encoding="utf-8") as f:
            ns.var += [l.strip() for l in f if "=" in l]
    bins = {}
    for b in ns.bin:
        k, v = b.split("=", 1)
        bins.setdefault(k, v)
    vars_ = dict(v.split("=", 1) for v in ns.var)
    with open(ns.plan, "r", encoding="utf-8") as f:
        plan = json.load(f)
    os.makedirs(ns.logdir, exist_ok=True)

    def sub(x):
        if isinstance(x, str):
            for k, v in vars_.items():
                x = x.replace("{" + k + "}", v)
            return x
        if isinstance(x, list):
            return [sub(y) for y in x]
        if isinstance(x, dict):
            return {k: sub(v) for k, v in x.items()}
        return x

    plan = [sub(a) for a in plan if not ns.only or re.search(ns.only, a["name"])]
    if plan and ns.rotate:
        k = ns.rotate % len(plan)
        plan = plan[k:] + plan[:k]
    for rep in range(ns.reps):
        order = plan[rep % max(1, len(plan)):] + plan[:rep % max(1, len(plan))] if ns.reps > 1 else plan
        for a in order:
            bindir = bins.get(a["bin"])
            row = {"name": a["name"], "kind": a["kind"], "bin": a["bin"], "rep": rep, "args": a.get("args"), "env": a.get("env"),
                   "group": a.get("group"), "t_start": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if not bindir or not os.path.isdir(bindir):
                row["error"] = "no bin dir for %r" % a["bin"]
            else:
                env = make_env(bindir, a.get("env"))
                logf = os.path.join(ns.logdir, "%s_r%d.log" % (re.sub(r"[^A-Za-z0-9_.-]", "_", a["name"]), rep))
                try:
                    if a["kind"] == "bench":
                        row.update(do_bench(a, bindir, env, logf))
                    elif a["kind"] == "server":
                        row.update(do_server(a, bindir, env, logf, ns.port))
                    elif a["kind"] == "ppl":
                        row.update(do_ppl(a, bindir, env, logf))
                    elif a["kind"] == "cmd":
                        row.update(do_cmd(a, bindir, env, logf))
                    else:
                        row["error"] = "unknown kind"
                except Exception as ex:  # noqa: BLE001
                    row["error"] = "harness: %r" % (ex,)
            with open(ns.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            summ = {k: row.get(k) for k in ("rc", "rc_hex", "healthy", "crashed", "load_s", "wall_s", "error")}
            if row.get("tests"):
                summ["ts"] = ["%s/%s@%s=%.1f" % (t.get("n_prompt"), t.get("n_gen"), t.get("n_depth"), t.get("avg_ts") or 0) for t in row["tests"]]
            if row.get("requests"):
                summ["req"] = [((r.get("timings") or {}).get("predicted_per_second"), (r.get("timings") or {}).get("draft_n"),
                                (r.get("timings") or {}).get("draft_n_accepted"), r.get("error")) for r in row["requests"]]
            print("[q4run] %s r%d %s" % (a["name"], rep, json.dumps(summ)), flush=True)


if __name__ == "__main__":
    main()
