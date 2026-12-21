#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Row 281 server driver: adapted from o1 row 268 (run268.py / run268w.py) via r13 r108 run108.py.
# Both binaries carry #792 (route4) and #802 (QUERY_TILES); only the test binary carries 108-fa-pack-k8.
# Every arm runs GGML_CPU_Q4K_ROUTE4=1 GGML_CPU_FA_QUERY_TILES=1. Arms: P (parent bin), OFF / OFF_aa (test bin, PACK_K8 unset / 0),
# ON / ON_aa (test bin, PACK_K8=1), TRACE (=trace, once). Linux + Windows. Additions for row 281:
#   --pin auto : one logical CPU per physical core, cores of the first L3 domain (CCD) first, set as the process affinity
#                (Linux sched_setaffinity in the child; Windows SetProcessAffinityMask right after spawn) + OMP_PLACES=cores
#                OMP_PROC_BIND=close, so the 8 / 16 OpenMP workers sit one per core.
#   --rounds R --max-rounds M --band-target PCT --deadline-min D : after R rounds keep adding rotated rounds while the
#                follow4032 L=64 A/A band (median over rounds of |OFF-OFF_aa|/OFF and |ON-ON_aa|/ON, max of the two) is
#                >= PCT, up to M rounds or until the next round would pass D minutes.
import argparse, json, os, signal, statistics, subprocess, sys, time, urllib.request
WIN = os.name == "nt"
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
ap.add_argument("--quick", action="store_true", help="smoke: 1 rep, lengths 64,128, no cold pp4096")
ap.add_argument("--no-cold", action="store_true", help="skip the cold pp4096 cell")
ap.add_argument("--pin", choices=["auto", "none"], default="auto")
ap.add_argument("--max-rounds", type=int, default=0)
ap.add_argument("--band-target", type=float, default=2.0)
ap.add_argument("--deadline-min", type=float, default=0)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
TH = a.threads or (8 if a.leg == "gemma" else 12)
LENGTHS = [int(x) for x in a.lengths.split(",")]
if a.quick:
    a.reps, LENGTHS = 1, [64, 128]
URL = f"http://127.0.0.1:{a.port}"
T_START = time.time()

def topo():
    """[(l3_id, core_key, first_logical_cpu)] one entry per physical core."""
    cores = {}
    if WIN:
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        n = ctypes.c_ulong(0)
        k32.GetLogicalProcessorInformation(None, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        if not k32.GetLogicalProcessorInformation(buf, ctypes.byref(n)):
            raise OSError(ctypes.get_last_error())
        raw = buf.raw[: n.value]
        core_masks, l3_masks = [], []
        for off in range(0, len(raw) - 31, 32):                 # SYSTEM_LOGICAL_PROCESSOR_INFORMATION, 32 B on x64
            mask = int.from_bytes(raw[off:off + 8], "little"); rel = int.from_bytes(raw[off + 8:off + 12], "little")
            if rel == 0:
                core_masks.append(mask)
            elif rel == 2 and raw[off + 16] == 3:                # RelationCache, Level 3
                l3_masks.append(mask)
        for cm in core_masks:
            first = (cm & -cm).bit_length() - 1
            l3 = next((i for i, lm in enumerate(sorted(set(l3_masks))) if lm & cm), 0)
            cores[cm] = (l3, cm, first)
    else:
        base = Path("/sys/devices/system/cpu")
        for d in base.glob("cpu[0-9]*"):
            c = int(d.name[3:])
            if c not in os.sched_getaffinity(0):
                continue
            try:
                sib = (d / "topology" / "thread_siblings_list").read_text().strip()
            except OSError:
                continue
            try:
                l3 = int((d / "cache" / "index3" / "id").read_text())
            except (OSError, ValueError):
                l3 = 0
            prev = cores.get(sib)
            if prev is None or c < prev[2]:
                cores[sib] = (l3, sib, c)
    return sorted(cores.values(), key=lambda x: (x[0], x[2]))

PIN_CPUS = []
if a.pin == "auto":
    try:
        tp = topo()
        PIN_CPUS = [x[2] for x in tp[:TH]] if len(tp) >= TH else []
        print(f"pin: {len(tp)} physical cores, L3 domains {sorted({x[0] for x in tp})}, using logical CPUs {PIN_CPUS} "
              f"(L3 {[x[0] for x in tp[:TH]]})", flush=True)
    except Exception as e:
        print(f"pin: topology failed ({e!r}); running unpinned", flush=True)
(OUT / "pin.json").write_text(json.dumps({"pin": a.pin, "cpus": PIN_CPUS, "threads": TH}))

def set_affinity_win(p):
    import ctypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    mask = sum(1 << c for c in PIN_CPUS)
    if not k32.SetProcessAffinityMask(int(p._handle), mask):
        raise OSError(ctypes.get_last_error())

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
    env["GGML_CPU_FA_QUERY_TILES"] = "1"
    env.pop("GGML_CPU_FA_PACK_K8", None)
    if env_tiles is not None:
        env["GGML_CPU_FA_PACK_K8"] = env_tiles
    for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env[k] = ""
    if PIN_CPUS:
        env["OMP_PLACES"] = "cores"; env["OMP_PROC_BIND"] = "close"
    log = OUT / "srv" / f"{label}_r{rnd}.log"; log.parent.mkdir(exist_ok=True)
    rows = []
    with open(log, "w", encoding="utf-8") as lf:
        if WIN:
            p = subprocess.Popen(argv(binp), stdout=lf, stderr=subprocess.STDOUT, env=env)
            if PIN_CPUS:
                set_affinity_win(p)
        else:
            pre = (lambda: os.sched_setaffinity(0, PIN_CPUS)) if PIN_CPUS else None
            p = subprocess.Popen(argv(binp), stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True, preexec_fn=pre)
        with open(OUT / "pids.txt", "a") as pf:
            pf.write(f"{p.pid}\n")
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
            if WIN:
                p.terminate()
            else:
                os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                if WIN:
                    p.kill()
                else:
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait()
    txt = log.read_text(errors="replace")
    eng = [l for l in txt.splitlines() if "GGML_CPU_FA_PACK_K8 D=" in l]
    r4 = sum("GGML_CPU_Q4K_ROUTE4=1) engaged" in l for l in txt.splitlines())
    with open(OUT / "results.jsonl", "a") as f:
        for r in rows:
            r["route4_lines"] = r4
            f.write(json.dumps(r) + "\n")
    with open(OUT / "engagement.jsonl", "a") as f:
        f.write(json.dumps({"arm": label, "round": rnd, "trace_lines": len(eng), "uniq": sorted(set(
            l[l.index("GGML_CPU_FA_PACK_K8"):] for l in eng)), "route4_lines": r4}) + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] {label} r{rnd}: {len(rows)} rows, trace {len(eng)}, route4 {r4}", flush=True)

ARMS = {"P": (a.bin_p, None), "OFF": (a.bin_x, None), "OFF_aa": (a.bin_x, "0"), "ON": (a.bin_x, "1"),
        "ON_aa": (a.bin_x, "1"), "TRACE": (a.bin_x, "trace")}
CYCLE = ["OFF", "ON", "ON_aa", "OFF_aa", "P"]                   # ARM 0/1/1/0 + parent, rotated every round
only = [x for x in a.only.split(",") if x]
if only:
    for x in only:
        run_arm(x, 0, *ARMS[x])
    sys.exit(0)
def main_band():
    per = {}
    for l in (OUT / "results.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["task"] == "follow4032" and r["L"] == 64 and r["prompt_ms"] and r["prompt_n"] == 64:
            per.setdefault((r["arm"], r["round"]), []).append(r["prompt_ms"])
    md = {k: statistics.median(v) for k, v in per.items()}
    sp = []
    for x, y in (("OFF", "OFF_aa"), ("ON", "ON_aa")):
        d = [abs(md[(x, r)] - md[(y, r)]) / md[(x, r)] for (arm, r) in md if arm == x and (y, r) in md]
        if d:
            sp.append(statistics.median(d))
    return 100 * max(sp) if sp else float("nan")

run_arm("TRACE", 0, *ARMS["TRACE"])                              # engagement first (also builds prompts.json)
maxr = max(a.rounds, a.max_rounds)
t_rounds = []
for rnd in range(maxr):
    t0 = time.time()
    k = rnd % len(CYCLE)
    for lab in CYCLE[k:] + CYCLE[:k]:
        run_arm(lab, rnd, *ARMS[lab])
    t_rounds.append(time.time() - t0)
    b = main_band()
    print(f"[{time.strftime('%H:%M:%S')}] round {rnd} done in {t_rounds[-1]:.0f} s; follow4032 L=64 A/A band {b:.2f}%", flush=True)
    if rnd + 1 >= a.rounds:
        if b == b and b < a.band_target:
            print(f"band {b:.2f}% < {a.band_target}% after {rnd + 1} rounds: stop", flush=True); break
        if a.deadline_min and (time.time() - T_START + max(t_rounds)) / 60 > a.deadline_min:
            print(f"deadline: band {b:.2f}% after {rnd + 1} rounds, next round would pass {a.deadline_min} min: stop", flush=True); break
print("run268 done")
