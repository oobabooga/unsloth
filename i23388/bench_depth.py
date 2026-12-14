#!/usr/bin/env python3
"""i23388 depth bench (Windows + Linux): fresh llama-server per arm and round; round order reversed on odd rounds.

  python bench_depth.py PLAN.json OUTDIR
plan = {"rounds": R, "depths": [8192, ...], "depths_by_round": {"0": [...]}, "optional_depths": [98304],
        "gen": 256, "budget_min": 95, "optional_cutoff_min": 40,
        "arms": [{"name", "argv": [...], "env": {...}, "unset": [...]}]}
Per depth: one chat request, a filler document of ~L tokens + an instruction, 256 greedy tokens out, thinking off.
A new document per depth and round (no prefix reuse). Rows -> OUTDIR/rows.jsonl; server logs OUTDIR/srv_<arm>_r<k>.log.
Server stopped by its exact PID (terminate, then kill)."""
import hashlib, json, os, random, re, subprocess, sys, time, urllib.request

PORT = 18488
WIN = os.name == "nt"
plan = json.load(open(sys.argv[1], encoding="utf-8")); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
T0 = time.time()
BUDGET = float(plan.get("budget_min", 95)) * 60
OPT_CUT = float(plan.get("optional_cutoff_min", 40)) * 60
WORDS = ("river stone market lantern copper winter garden signal harbor engine meadow archive pilot thunder violet canyon "
         "ledger orbit timber falcon marble cipher velvet summit quarry beacon the a of and to in on with old new quiet "
         "bright small large northern village keeper merchant sailor clock bridge tower road letter story").split()
TOPICS = ["a lighthouse keeper who finds a map", "a robot learning to paint", "two rival bakers in a small town",
          "a girl who can talk to rivers", "the last train before winter", "a clockmaker and a stolen key"]


def el():
    return time.time() - T0


def post(path, body, timeout=3600):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def health():
    try:
        return urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2).status == 200
    except Exception:
        return False


def doc(nwords, seed):
    r = random.Random(seed); out = []
    for i in range(nwords):
        out.append(r.choice(WORDS))
        if i % 15 == 14:
            out[-1] += "."
    return " ".join(out)


def chat(text, n):
    t0 = time.time()
    j = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n,
                                      "temperature": 0, "top_k": 1, "seed": 1, "stream": False,
                                      "chat_template_kwargs": {"enable_thinking": False}})
    tm = j.get("timings", {}); dn, da = tm.get("draft_n"), tm.get("draft_n_accepted")
    c = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return {"wall": round(time.time() - t0, 2), "n": j.get("usage", {}).get("completion_tokens"),
            "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "pp_tps": tm.get("prompt_per_second"),
            "tg_tps": tm.get("predicted_per_second"), "tg_ms": tm.get("predicted_ms"), "draft_n": dn, "draft_acc": da,
            "acc": (round(da / dn, 3) if dn else None), "sha": hashlib.sha1(c.encode()).hexdigest()[:10]}


KEEP = re.compile(r"graph splits|buffer size|MoE cache|moe_cache|lookups|failed to map|offloaded|fit:|flash_attn|"
                  r"n_ctx|n_seq|type_k|type_v|ctx_checkpoints|build:|system_info|ggml_cuda_init|Device \d|"
                  r"using device|error|abort|cannot map|copied|CPU_Mapped|host lookups", re.I)


def stop(p):
    if p.poll() is not None:
        return
    try:
        p.terminate(); p.wait(60)          # exact PID: TerminateProcess on Windows, SIGTERM elsewhere
    except Exception:
        try:
            p.kill(); p.wait(60)
        except Exception:
            pass


def run_arm(arm, rnd, depths):
    env = dict(os.environ)
    for k in arm.get("unset", []):
        env.pop(k, None)
    env.update(arm.get("env", {}))
    argv = list(arm["argv"]) + ["--port", str(PORT), "--host", "127.0.0.1"]
    logp = os.path.join(OUT, "srv_%s_r%d.log" % (arm["name"], rnd))
    fh = open(logp, "w", encoding="utf-8", errors="replace")
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    p = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **kw)
    t0 = time.time()
    while time.time() - t0 < 1200 and p.poll() is None and not health():
        time.sleep(1)
    row = {"arm": arm["name"], "round": rnd, "pid": p.pid, "start_el_s": round(t0 - T0), "load_s": round(time.time() - t0, 1),
           "argv": argv, "cells": []}
    print("[+%ds] r%d %s start pid=%d load=%.0fs" % (el(), rnd, arm["name"], p.pid, row["load_s"]), flush=True)
    if not health():
        row["error"] = "no server rc=%s" % p.poll()
    else:
        try:
            chat("Say hello in five words.", 16)
            tk = post("/tokenize", {"content": doc(2000, 7)}); per_word = len(tk["tokens"]) / 2000.0
            row["tok_per_word"] = round(per_word, 4)
            for L in depths:
                if L in plan.get("optional_depths", []) and el() > OPT_CUT:
                    row["cells"].append({"L": L, "skipped": "optional depth past cutoff (%.0f min)" % (el() / 60)})
                    continue
                if el() > BUDGET:
                    row["cells"].append({"L": L, "skipped": "budget"}); continue
                nw = int((L - 80) / per_word)
                topic = TOPICS[(rnd + L // 8192) % len(TOPICS)]
                text = doc(nw, 100003 * rnd + L) + "\n\nIgnore the text above. Write a long, detailed story about %s." % topic
                try:
                    r = chat(text, plan.get("gen", 256)); r["L"] = L
                except Exception as e:
                    r = {"L": L, "error": repr(e)[:300]}
                row["cells"].append(r)
                print("[+%ds] r%d %-6s L=%6d %s" % (el(), rnd, arm["name"], L, json.dumps(r)), flush=True)
        except Exception as e:
            row["error"] = repr(e)[:300]
    stop(p); row["rc"] = p.poll(); fh.close()
    try:
        lines = [ln.rstrip()[:300] for ln in open(logp, encoding="utf-8", errors="replace") if KEEP.search(ln)]
        row["log"] = lines[:250] + (["... %d more" % (len(lines) - 300)] + lines[-50:] if len(lines) > 300 else lines[250:300])
    except Exception:
        pass
    row["dur_s"] = round(time.time() - t0)
    with open(os.path.join(OUT, "rows.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    time.sleep(5)


arms = plan["arms"]
for rnd in range(plan.get("rounds", 2)):
    depths = plan.get("depths_by_round", {}).get(str(rnd), plan["depths"])
    order = arms[::-1] if rnd % 2 else list(arms)
    for a in order:
        if el() > BUDGET:
            print("[+%ds] budget spent: skip r%d %s" % (el(), rnd, a["name"]), flush=True)
            with open(os.path.join(OUT, "rows.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"arm": a["name"], "round": rnd, "error": "skipped: budget", "cells": []}) + "\n")
            continue
        run_arm(a, rnd, a.get("depths_r%d" % rnd) or a.get("depths") or depths)
print("BENCH DONE", flush=True)
