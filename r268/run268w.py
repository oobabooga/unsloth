#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Windows copy of run268.py (row 268 pin prep): process groups replaced by terminate/kill, --no-cold added.
# Row 268 server driver (o1 r193): GGML_CPU_FA_QUERY_TILES CPU-only A/B, one fresh llama-server per arm.
# Arms: P (parent binary = r14.2 + route4, no 51 patch), OFF (patched binary, switch unset), ON (patched, =1),
#       OFF_aa / ON_aa (repeats inside the same round = A/A band), TRACE (patched, =trace, once: engagement + extra ON).
# Every arm runs with GGML_CPU_Q4K_ROUTE4=1 (route4, pin #792) as in Studio's CPU plan.
# usage: run268.py LEG BIN_P BIN_X OUT --model M [--draft D] --text WIKI [--threads N] [--rounds R]
#   LEG gemma: Studio CPU argv (a1 r51 A.1), cached follow-ups 4032+L (L = 63..256), 960+64, cold pp4096, passkey greedy 128.
#   LEG qwen : Qwen3.5-9B argv (a1 r51 A.3), cold pp8192 (+128 greedy) and pp16384, ub 512.
import argparse, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("leg", choices=["gemma", "qwen"])
ap.add_argument("bin_p"); ap.add_argument("bin_x"); ap.add_argument("out")
ap.add_argument("--model", required=True); ap.add_argument("--draft", default="")
ap.add_argument("--text", required=True)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--port", type=int, default=18744)
ap.add_argument("--only", default="", help="comma list of arms for a smoke run (e.g. OFF,ON)")
ap.add_argument("--lengths", default="64,63,65,95,96,128,192,256")
ap.add_argument("--no-cold", action="store_true", help="skip the cold pp4096 cell")
ap.add_argument("--quick", action="store_true", help="smoke: 1 rep, lengths 64,128, no cold pp4096")
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
TH = a.threads or (8 if a.leg == "gemma" else 12)
LENGTHS = [int(x) for x in a.lengths.split(",")]
if a.quick:
    a.reps, LENGTHS = 1, [64, 128]
URL = f"http://127.0.0.1:{a.port}"

def argv(binp):
    s = str(Path(binp) / "llama-server")
    if a.leg == "gemma":
        v = [s, "-m", a.model, "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "65536",
             "--ubatch-size", "1120", "--cache-ram", "1049", "--fit", "on", "--metrics", "--kv-unified", "--jinja",
             "--verbosity", "4"]
        if a.draft:
            v += ["--model-draft", a.draft, "--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "3",
                  "--spec-draft-n-ubatch", "4", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48",
                  "--spec-ngram-mod-n-max", "64"]
        v += ["--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking":false}', "--ctx-checkpoints", "2"]
    else:
        v = [s, "-m", a.model, "--parallel", "1", "--flash-attn", "on", "--no-context-shift", "-c", "32768",
             "--gpu-layers", "0", "--fit", "off", "--metrics", "--jinja", "--verbosity", "4", "--load-mode", "none",
             "--no-mmproj-auto", "-ub", "512"]
    return v + ["--host", "127.0.0.1", "--port", str(a.port), "-t", str(TH), "-tb", str(TH)]

def post(path, body, timeout=3600):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def wait_ready(proc, t=900):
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

def comp(tokens, n_predict=1, n_probs=20):
    t0 = time.time()
    r = post("/completion", {"prompt": tokens, "id_slot": 0, "cache_prompt": True, "temperature": 0, "seed": 17,
                             "n_predict": n_predict, "n_probs": n_probs, "stream": False, "return_tokens": True})
    wall = (time.time() - t0) * 1000
    tm = r.get("timings", {})
    probs = r.get("completion_probabilities", [])
    ids = r.get("tokens") or [p.get("id") for p in probs]
    sig = json.dumps([[p.get("id"), p.get("logprob"), [[q.get("id"), q.get("logprob")] for q in p.get("top_logprobs", [])]]
                      for p in probs], separators=(",", ":"))
    return {"prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "cache_n": tm.get("cache_n"),
            "predicted_n": tm.get("predicted_n"), "predicted_per_second": tm.get("predicted_per_second"),
            "wall_ms": wall, "ids": ids, "text": r.get("content", ""), "sig": sig}

# ---------------------------------------------------------------- prompts (built once, token arrays shared by every arm)
PJ = OUT / "prompts.json"
PASSKEY = "731904"

def build_prompts():
    txt = Path(a.text).read_text(encoding="utf-8", errors="replace")
    toks = post("/tokenize", {"content": txt[:2_000_000], "add_special": False})["tokens"]
    P = {"leg": a.leg}
    if a.leg == "gemma":
        # passkey doc: one user turn = [template head][wikitext tokens with a secret code in the middle][question +
        # generation prompt]. Token arrays are concatenated so the whole prompt is exactly 4096 tokens: the first 4032
        # are the cached prefix, the last 64 (doc tail + question + generation prompt) are the engaged Q=64 suffix.
        # Two questions share one 4032-token prefix (template head + wikitext with the secret code at body token 1800):
        #   q64  : "what is the secret code" -> stock must answer 731904 (coherence sanity at 4032 + 64)
        #   s64  : "summarize the document"  -> 128 greedy tokens (identity + not degenerate + decode speed)
        # each suffix is exactly 64 tokens = doc tail + question + generation prompt, i.e. one engaged Q=64 ubatch.
        tk = lambda t, sp: post("/tokenize", {"content": t, "add_special": sp, "parse_special": True})["tokens"]
        def parts(q):
            S = post("/apply-template", {"messages": [{"role": "user", "content": "DOCMARK" + q}], "add_generation_prompt": True,
                                         "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
            i = S.index("DOCMARK")
            return S, i, tk(S[:i], True), tk(S[i + len("DOCMARK"):], False)
        key = tk(f"\n\nIMPORTANT: the secret code is {PASSKEY}. Remember it.\n\n", False)
        body = toks[200_000:206_000]
        doc = body[:1800] + key + body[1800:]
        seqs = {}
        for name, q in (("q64", "\n\nQuestion: what is the secret code stated in the document above? Answer with the code only."),
                        ("s64", "\n\nSummarize the document above in five plain sentences.")):
            S, i, head, tail = parts(q)
            if len(tail) > 60:
                raise RuntimeError(f"{name}: question + generation prompt is {len(tail)} tokens (> 60)")
            seq = head + doc[: 4096 - len(head) - len(tail)] + tail
            assert len(seq) == 4096, len(seq)
            seqs[name] = seq
            P["template_head"] = S[:i][-200:]
        assert seqs["q64"][:4032] == seqs["s64"][:4032]
        P["doc4032"], P["q64"], P["s64"] = seqs["q64"][:4032], seqs["q64"][4032:], seqs["s64"][4032:]
        # suffix pool: disjoint wikitext slices (each rep / length its own so nothing is reused)
        P["pool"] = toks[400_000:400_000 + 40_000] if len(toks) > 440_000 else toks[-40_000:]
        P["cold4096"] = toks[100_000:104_096]
    else:
        P["cold8192"] = toks[0:8192]
        P["cold16384"] = toks[20_000:36_384]
    PJ.write_text(json.dumps(P))
    return P

def suffix(P, L, k, avoid):
    pool = P["pool"]; off = (k * 977 + L * 131) % (len(pool) - L - 2)
    s = pool[off:off + L]
    while s[0] == avoid:
        off += 1; s = pool[off:off + L]
    return s

# ---------------------------------------------------------------- one arm = one fresh server process
def run_arm(label, rnd, binp, env_tiles):
    env = dict(os.environ)
    env["GGML_CPU_Q4K_ROUTE4"] = "1"
    env.pop("GGML_CPU_FA_QUERY_TILES", None)
    if env_tiles is not None:
        env["GGML_CPU_FA_QUERY_TILES"] = env_tiles
    for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env[k] = ""
    log = OUT / "srv" / f"{label}_r{rnd}.log"; log.parent.mkdir(exist_ok=True)
    rows = []
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(argv(binp), stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            load_s = wait_ready(p)
            P = json.loads(PJ.read_text()) if PJ.exists() else build_prompts()
            comp(P["pool"][-32:] if "pool" in P else P["cold16384"][-32:], 4)                     # warmup (no shared prefix)
            def rec(task, L, k, r):
                r.update({"arm": label, "round": rnd, "task": task, "L": L, "rep": k, "load_s": load_s})
                rows.append(r)
            if a.leg == "gemma":
                pre = P["doc4032"]
                g = comp(pre, 1)                                                                  # prime (cost not measured)
                rec("sanity_greedy", 64, 0, comp(pre + P["q64"], 32))                             # passkey, engaged Q=64
                comp(pre, 1, 0)
                rec("greedy_long", 64, 0, comp(pre + P["s64"], 128))                              # 128 greedy tokens
                for L in LENGTHS:
                    for k in range(a.reps):
                        g = comp(pre, 1, 0)
                        rec("follow4032", L, k, comp(pre + suffix(P, L, k, g["ids"][0] if g["ids"] else -1), 1))
                # 960 + 64: after the full SWA reprocess of the 960 prefix the server restores its own checkpoint at 955 and
                # evaluates 69 (65 + 4) tokens in every arm (local r193 smoke); summ268 checks the count is equal across arms.
                pre960 = pre[:960]
                for k in range(a.reps):
                    g = comp(pre960, 1, 0)
                    rec("follow960", 64, k, comp(pre960 + suffix(P, 64, 100 + k, g["ids"][0] if g["ids"] else -1), 1))
                if not a.quick and not a.no_cold:
                    for k in range(min(2, a.reps)):
                        cold = P["cold4096"][k:] + P["cold4096"][:k]                              # fresh first token
                        rec("cold4096", 4096, k, comp(cold, 1))
            else:
                # one rep per process (rounds give the spread); 8192 also yields 128 greedy tokens (identity + decode d8k)
                rec("cold8192", 8192, 0, comp(P["cold8192"], 128))
                rec("cold16384", 16384, 0, comp(P["cold16384"], 1))
        finally:
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
    txt = log.read_text(errors="replace")
    eng = [l for l in txt.splitlines() if "GGML_CPU_FA_QUERY_TILES Q=" in l]
    r4 = sum("GGML_CPU_Q4K_ROUTE4=1) engaged" in l for l in txt.splitlines())
    with open(OUT / "results.jsonl", "a") as f:
        for r in rows:
            r["route4_lines"] = r4
            f.write(json.dumps(r) + "\n")
    with open(OUT / "engagement.jsonl", "a") as f:
        f.write(json.dumps({"arm": label, "round": rnd, "trace_lines": len(eng), "uniq": sorted(set(
            l[l.index("GGML_CPU_FA_QUERY_TILES"):] for l in eng)), "route4_lines": r4}) + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] {label} r{rnd}: {len(rows)} rows, trace {len(eng)}, route4 {r4}", flush=True)

ARMS = {"P": (a.bin_p, None), "OFF": (a.bin_x, None), "OFF_aa": (a.bin_x, "0"), "ON": (a.bin_x, "1"),
        "ON_aa": (a.bin_x, "1"), "TRACE": (a.bin_x, "trace")}
CYCLE = ["OFF", "ON", "ON_aa", "OFF_aa", "P"]                   # ARM 0/1/1/0 + parent, rotated every round
only = [x for x in a.only.split(",") if x]
if only:
    for x in only:
        run_arm(x, 0, *ARMS[x])
    sys.exit(0)
run_arm("TRACE", 0, *ARMS["TRACE"])                              # engagement first (also builds prompts.json)
for rnd in range(a.rounds):
    k = rnd % len(CYCLE)
    for lab in CYCLE[k:] + CYCLE[:k]:
        run_arm(lab, rnd, *ARMS[lab])
print("run268 done")
