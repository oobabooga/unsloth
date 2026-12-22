#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run332.py BIN_P BIN_X OUT --model M [--draft D] --text WIKI [--threads N] [--rounds 5] [--n-predict 512]      (row 332, driver from row 328)
CPU-only server A/B of GGML_CPU_REPACK_Q51 on Gemma-4-26B-A4B, Studio's CPU argv, one fresh llama-server per launch.
Arms: P (binary without the patch), R (patched, switch unset), R_aa (switch 0), Q (switch 1). Every launch sends the same requests in the same
order: warm-up, d0 (prose), code, d2k, d16k; greedy, top-20 logprobs, no prompt cache. /completion, so ids hold reasoning and content."""
import argparse, hashlib, json, os, re, signal, subprocess, time, urllib.request
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("bin_p"); ap.add_argument("bin_x"); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--draft", default="")
ap.add_argument("--text", required=True); ap.add_argument("--threads", type=int, default=0); ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--port", type=int, default=18832); ap.add_argument("--n-predict", type=int, default=512); ap.add_argument("--cells", default="d0,code,d2k,d16k")
a = ap.parse_args(); OUT = Path(a.out); (OUT / "srv").mkdir(parents=True, exist_ok=True); TH = a.threads or os.cpu_count() // 2; URL = "http://127.0.0.1:%d" % a.port
ASK = {"d0": (0, "Write an original story of about 600 words about a lighthouse keeper who finds a map in a bottle."),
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


def launch(arm, rnd, b, sw):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES=""); env.pop("GGML_CPU_REPACK_Q51", None)
    if sw is not None: env["GGML_CPU_REPACK_Q51"] = sw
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


ARMS = {"P": (a.bin_p, None), "R": (a.bin_x, None), "R_aa": (a.bin_x, "0"), "Q": (a.bin_x, "1")}; CYCLE = ["R", "Q", "P", "R_aa"]
for rnd in range(a.rounds):
    k = rnd % 4
    for arm in CYCLE[k:] + CYCLE[:k]: launch(arm, rnd, *ARMS[arm])
print("run332 done")
