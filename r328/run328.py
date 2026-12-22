#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# o1 r209 row 328 server driver (from the o1 r204 / row 287 run204.py): CPU-only decode A/B for GGML_CPU_FA_V4 (a2 r53) on top of
# GGML_CPU_FA_DECODE_ROWS=1, which is on in every arm. One fresh llama-server per launch, Studio's CPU argv.
# Arms: P (binary without the patch), R (patched, switch unset), R_aa (switch =0), V (switch =1). TRACE once (engagement lines), COUNT once
# (a separate counting binary: how many rows really run in groups of four; never timed).
# Cells: d0, d8k, d16k, greedy, top-20 logprobs. ids cover reasoning and content (raw /completion, no chat parsing).
# usage: run328.py LEG BIN_P BIN_X BIN_C OUT --model M [--draft D] --text WIKI [--threads N] [--rounds R] [--n-predict N]
import argparse, hashlib, json, os, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("leg", choices=["gemma", "qwen"])
ap.add_argument("bin_p"); ap.add_argument("bin_x"); ap.add_argument("bin_c"); ap.add_argument("out")
ap.add_argument("--model", required=True); ap.add_argument("--draft", default="")
ap.add_argument("--text", required=True)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--port", type=int, default=18804)
ap.add_argument("--depths", default="0,8192,16384")
ap.add_argument("--n-predict", type=int, default=256)
ap.add_argument("--only", default="")
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
TH = a.threads or (os.cpu_count() // 2)
URL = f"http://127.0.0.1:{a.port}"
DEPTHS = [int(x) for x in a.depths.split(",")]

def argv(binp):
    s = str(Path(binp) / "llama-server")
    v = [s, "-m", a.model, "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "65536",
         "--fit", "on", "--metrics", "--kv-unified", "--jinja", "--verbosity", "4", "--load-mode", "none"]
    if a.leg == "gemma":
        v += ["--ubatch-size", "1120", "--cache-ram", "1049"]
        if a.draft:
            v += ["--model-draft", a.draft, "--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "3",
                  "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64"]
        v += ["--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking":false}', "--ctx-checkpoints", "2"]
    else:
        v += ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48",
              "--spec-ngram-mod-n-max", "64", "--no-mmproj-auto"]
    return v + ["--host", "127.0.0.1", "--port", str(a.port), "-t", str(TH), "-tb", str(TH)]

def post(path, body, timeout=7200):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def wait_ready(proc, t=1200):
    t0 = time.time()
    while time.time() - t0 < t:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc {proc.returncode}")
        try:
            with urllib.request.urlopen(URL + "/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("server not ready")

def comp(tokens, n_predict):
    r = post("/completion", {"prompt": tokens, "id_slot": 0, "cache_prompt": False, "temperature": 0, "seed": 17,
                             "n_predict": n_predict, "n_probs": 20, "stream": False, "return_tokens": True})
    tm = r.get("timings", {})
    probs = r.get("completion_probabilities", [])
    ids = r.get("tokens") or [p.get("id") for p in probs]
    top = [[[q.get("id"), q.get("logprob")] for q in p.get("top_logprobs", [])] for p in probs]
    # ids of the raw completion cover reasoning + content (no chat parsing on /completion)
    return {"prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "predicted_n": tm.get("predicted_n"),
            "predicted_ms": tm.get("predicted_ms"), "tg": tm.get("predicted_per_second"),
            "draft_n": tm.get("draft_n"), "draft_accepted_n": tm.get("draft_n_accepted"),
            "ids_sha": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16], "ids": ids, "top": top}

PJ = OUT / "prompts.json"
def build_prompts():
    txt = Path(a.text).read_text(errors="replace")
    toks = post("/tokenize", {"content": txt[:3_000_000], "add_special": False})["tokens"]
    tk = lambda t, sp: post("/tokenize", {"content": t, "add_special": sp, "parse_special": True})["tokens"]
    P = {}
    for d in DEPTHS:
        q = "Explain in detail how a CPU cache hierarchy works." if d == 0 else \
            "Summarize the document above in five bullet points, then name its three main subjects."
        S = post("/apply-template", {"messages": [{"role": "user", "content": "DOCMARK" + q}], "add_generation_prompt": True})["prompt"]
        head, tail = S.split("DOCMARK")
        P[str(d)] = tk(head, True) + toks[1000:1000 + d] + tk(tail, False)
    PJ.write_text(json.dumps(P))
    return P

def run_arm(label, rnd, binp, rows_env, v4_env):
    env = dict(os.environ)
    for k, v in (("GGML_CPU_FA_DECODE_ROWS", rows_env), ("GGML_CPU_FA_V4", v4_env), ("GGML_CPU_FA_DECODE_SPLIT", None)):
        env.pop(k, None)
        if v is not None:
            env[k] = v
    for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env[k] = ""
    log = OUT / "srv" / f"{label}_r{rnd}.log"; log.parent.mkdir(exist_ok=True)
    rows = []
    with open(log, "w") as lf:
        p = subprocess.Popen(argv(binp), stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            load_s = wait_ready(p)
            P = json.loads(PJ.read_text()) if PJ.exists() else build_prompts()
            comp(P[str(DEPTHS[0])][:64], 4)                                                    # warmup
            for d in DEPTHS:
                r = comp(P[str(d)], a.n_predict)
                r.update({"arm": label, "round": rnd, "depth": d, "load_s": load_s})
                rows.append(r)
        finally:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL); p.wait()
    txt = log.read_text(errors="replace").splitlines()
    eng_r = [l for l in txt if "GGML_CPU_FA_DECODE_ROWS engaged" in l]
    eng_s = [l for l in txt if "GGML_CPU_FA_V4 engaged" in l]
    cnt = [l[l.index("FA_COUNT"):] for l in txt if "FA_COUNT" in l]
    nthr = [l for l in txt if "system_info: n_threads" in l][:1]
    with open(OUT / "results.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(OUT / "engagement.jsonl", "a") as f:
        f.write(json.dumps({"arm": label, "round": rnd, "rows_lines": len(eng_r), "v4_lines": len(eng_s), "count": cnt,
                            "uniq": sorted(set(re.sub(r" cols=.*", "", l[l.index("GGML_CPU_FA"):]) for l in eng_r + eng_s)), "threads": nthr}) + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] {label} r{rnd}: " + ", ".join(f"d{r['depth']} {r['tg']:.2f} t/s" for r in rows), flush=True)

ARMS = {"P": (a.bin_p, "1", None), "R": (a.bin_x, "1", None), "R_aa": (a.bin_x, "1", "0"), "V": (a.bin_x, "1", "1"),
        "TRACE": (a.bin_x, "trace", "trace"), "COUNT": (a.bin_c, "1", "1")}
CYCLE = ["R", "V", "P", "R_aa"]
only = [x for x in a.only.split(",") if x]
if only:
    for x in only:
        run_arm(x, 0, *ARMS[x])
    sys.exit(0)
run_arm("TRACE", 0, *ARMS["TRACE"])
run_arm("COUNT", 0, *ARMS["COUNT"])
for rnd in range(a.rounds):
    k = rnd % len(CYCLE)
    for lab in CYCLE[k:] + CYCLE[:k]:
        run_arm(lab, rnd, *ARMS[lab])
print("run328 done")
