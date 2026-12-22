#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_q51.py BIN OUT --model M [--draft D] --text WIKI --arms NAME:K=V+K=V,... (driver of row 332, one binary, arms by env; first arm = base)
CPU-only server A/B on Gemma-4-26B-A4B, Studio's CPU argv, one fresh llama-server per launch; greedy, ids and top-20 logprobs recorded.
Gates: EXACT (ids and top-20 logprobs of all arms and rounds equal), BADHOST (arm aa over 2% off base). SPEED = median of paired rounds."""
import argparse, hashlib, json, os, re, signal, subprocess, time, urllib.request
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("bin_x"); ap.add_argument("out"); ap.add_argument("--arms", required=True); ap.add_argument("--model", required=True); ap.add_argument("--draft", default="")
ap.add_argument("--text", required=True); ap.add_argument("--threads", type=int, default=0); ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--port", type=int, default=18832); ap.add_argument("--n-predict", type=int, default=512); ap.add_argument("--cells", default="d0,code,d2k,d16k")
a = ap.parse_args(); OUT = Path(a.out); (OUT / "srv").mkdir(parents=True, exist_ok=True); TH = a.threads or os.cpu_count() // 2; URL = "http://127.0.0.1:%d" % a.port
ASK = {"d0": (0, "Write an original story of about 600 words about a lighthouse keeper who finds a map in a bottle."),
       "d4k": (4096, "Summarize the document above in five bullet points, then name its three main subjects."),
       "code": (0, "Write a Python class for an LRU cache with get, put and delete, type hints and docstrings, then ten unit tests for it."),
       "d2k": (2048, "Summarize the document above in five bullet points, then name its three main subjects."),
       "d16k": (16384, "Summarize the document above in five bullet points, then name its three main subjects.")}
CELLS = a.cells.split(",")


def argv(b):
    v = [b + "/llama-server", "-m", a.model, "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "65536", "--fit", "on", "--metrics", "--kv-unified", "--jinja", "--verbosity", "4",
         "--load-mode", "none", "--ubatch-size", "1120", "--cache-ram", "1049"]
    if a.draft: v += ["--model-draft", a.draft, "--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "3", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64"]
    return v + ["--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking":false}', "--ctx-checkpoints", "2", "--host", "127.0.0.1", "--port", str(a.port), "-t", str(TH), "-tb", str(TH)]


def post(path, body):
    with urllib.request.urlopen(urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=7200) as r: return json.loads(r.read())


def comp(tokens, n):
    r = post("/completion", {"prompt": tokens, "id_slot": 0, "cache_prompt": False, "temperature": 0, "seed": 17, "n_predict": n, "n_probs": 20, "stream": False, "return_tokens": True})
    t = r.get("timings", {}); p = r.get("completion_probabilities", []); ids = r.get("tokens") or [x.get("id") for x in p]
    return {"prompt_n": t.get("prompt_n"), "pp": t.get("prompt_per_second"), "n": t.get("predicted_n"), "tg": t.get("predicted_per_second"), "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
            "ids": ids, "top_sha": hashlib.sha256(json.dumps([[[q.get("id"), q.get("logprob")] for q in x.get("top_logprobs", [])] for x in p]).encode()).hexdigest(), "n_top": len(p)}


def prompts():
    f = OUT / "prompts.json"
    if f.exists(): return json.loads(f.read_text())
    tk = lambda t, sp: post("/tokenize", {"content": t, "add_special": sp, "parse_special": True})["tokens"]  # noqa: E731
    doc = post("/tokenize", {"content": Path(a.text).read_text(errors="replace")[:600000], "add_special": False})["tokens"]; P = {}
    for c in CELLS:
        d, q = ASK[c]; h, t = post("/apply-template", {"messages": [{"role": "user", "content": "DOCMARK" + q}], "add_generation_prompt": True})["prompt"].split("DOCMARK"); P[c] = tk(h, True) + doc[1000:1000 + d] + tk(t, False)
    f.write_text(json.dumps(P)); return P


def launch(arm, rnd, b, extra):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES=""); env.update(extra); env["LD_LIBRARY_PATH"] = b + ":" + env.get("LD_LIBRARY_PATH", "")
    subprocess.run(["sh", "-c", "cat '%s' %s > /dev/null" % (a.model, "'%s'" % a.draft if a.draft else "")])   # the load time of every arm starts from the page cache
    log = OUT / "srv" / ("%s_r%d.log" % (arm, rnd)); rows = []; hwm = 0
    with open(log, "w") as lf:
        t0 = time.time(); p = subprocess.Popen(argv(b), stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            while True:
                if p.poll() is not None: raise RuntimeError("server exited rc %s" % p.returncode)
                if time.time() - t0 > 1200: raise RuntimeError("server not ready")
                try:
                    with urllib.request.urlopen(URL + "/health", timeout=5) as r:
                        if r.status == 200: break
                except OSError: pass
                time.sleep(0.1)
            load = time.time() - t0; P = prompts(); comp(P[CELLS[0]][:64], 8)
            for c in CELLS: rows.append(dict(comp(P[c], a.n_predict), arm=arm, round=rnd, cell=c, load_s=round(load, 2)))
            hwm = int(re.search(r"VmHWM:\s+(\d+)", open("/proc/%d/status" % p.pid).read())[1]) // 1024
        finally:
            os.killpg(p.pid, signal.SIGTERM)
            try: p.wait(30)
            except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
    bufs = [float(x) for x in re.findall(r"CPU_REPACK model buffer size = +([\d.]+)", log.read_text(errors="replace"))]
    with open(OUT / "results.jsonl", "a") as f: [f.write(json.dumps(dict(r, repack_mib=sum(bufs), hwm_mib=hwm)) + "\n") for r in rows]
    print("[%s] %s r%d load %.1f s repack %.1f MiB: %s" % (time.strftime("%H:%M:%S"), arm, rnd, load, sum(bufs), ", ".join("%s %.2f" % (r["cell"], r["tg"] or 0) for r in rows)), flush=True)


import statistics as st
ARMS = {x.split(":")[0]: dict(kv.split("=") for kv in x.split(":")[1].split("+") if kv) for x in a.arms.split(",")}; CYCLE = list(ARMS)
print("ARMS", json.dumps(ARMS), flush=True)
for rnd in range(a.rounds):
    k = rnd % len(CYCLE)
    for arm in CYCLE[k:] + CYCLE[:k]:
        try: launch(arm, rnd, a.bin_x, ARMS[arm])
        except Exception as e: print("LAUNCH FAILED", arm, rnd, repr(e), flush=True)
rows = [json.loads(l) for l in open(OUT / "results.jsonl")]; by = {(r["arm"], r["cell"], r["round"]): r for r in rows}; N = range(a.rounds); B = CYCLE[0]
miss = [(x, c, n) for x in CYCLE for c in CELLS for n in N if (x, c, n) not in by]; print("CLEAN", "PASS" if not miss else "FAIL %s" % miss[:8])
ref = {c: next((by[B, c, n] for n in N if (B, c, n) in by), None) for c in CELLS}
bad = [k for k, r in by.items() if not r["ids"] or not r["n_top"] or ref[k[1]] is None or r["ids"] != ref[k[1]]["ids"] or r["top_sha"] != ref[k[1]]["top_sha"]]; print("EXACT", "PASS" if not bad else "FAIL %s" % sorted(bad)[:12])
for x in CYCLE: print("REPACK_MIB", x, sorted({round(r["repack_mib"], 1) for r in rows if r["arm"] == x}), "RSS", max([r["hwm_mib"] for r in rows if r["arm"] == x] or [0]), "LOAD", round(st.median([r["load_s"] for r in rows if r["arm"] == x] or [0]), 2))
for m in ("tg", "pp"):
    for c in CELLS:
        for x in CYCLE:
            v = [by[x, c, n][m] for n in N if (x, c, n) in by]; q = [100 * (by[x, c, n][m] / by[B, c, n][m] - 1) for n in N if (x, c, n) in by and (B, c, n) in by]
            if v: print("SUM %s %-5s %-6s %8.2f [%.2f-%.2f]  %+.2f%% [%+.2f to %+.2f] n=%d prompt=%s acc=%s/%s" % (m, c, x, st.median(v), min(v), max(v), st.median(q), min(q), max(q), len(v), ref[c]["prompt_n"], ref[c]["draft_acc"], ref[c]["draft_n"]), flush=True)
print("run_q51 done")
