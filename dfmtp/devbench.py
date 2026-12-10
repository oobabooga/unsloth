#!/usr/bin/env python3
"""devbench.py: Qwen4-35B-A3B drafter choice (none / MTP n2 / MTP n3 / DFlash2 n3,n4,n5,n5-adaptive) on one llama-server build.
Standard library only; Linux, macOS, Windows.

  python3 -u devbench.py --bin LLAMA_SERVER --model Q4KXL_SHARD1 --draft DFLASH_Q8_0.gguf --out DIR
        [--iq4 IQ4XS_SHARD1] [--dev studio-backend: metal|vulkan|apu|rocm] [--extra "..."] [--rounds 3] [--arms a,b] [--ready-s 1800]

Arms (fresh server per arm and round, warm-up request, rounds rotated: round r starts at arm r mod n):
  -np 1 shape (the external 5090 tester's): -c 32768 -np 1 -fa on, f16 KV, llama.cpp defaults otherwise.
    N0 no drafter | M2 / M3 MTP depth 2 / 3 | D3 D4 D5 DFlash2 n_max | D5A DFlash2 n5 + --spec-draft-adaptive | AA-M2 repeat of M2
    IQ4_XS (with --iq4): I-N0 I-M2 I-M3 I-D3 I-D5
  Studio shape (Studio's Qwen4 template: -np 4 --kv-unified -c 131072 --fit on, -ub 1024 --fit-target 1216 except on Metal):
    S-M2 S-M3 S-D3 S-D5 (DFlash2 without --spec-draft-adaptive: Studio adds it only on CUDA)
  MTP arms carry --spec-draft-sampling probabilistic (Studio adds it to every MTP launch).
Prompts per launch: story, explain, copy (~3K-token file rewrite), json: greedy, thinking off; think: thinking on, T 1.0 top_k 20
top_p 0.95; flappy1 / flappy2: "Create a Flappy Bird game in HTML" then "Fix bugs" with the arm's own turn-1 answer in history,
greedy, thinking off. Decode tok/s = server timings.predicted_per_second; accept = draft_n_accepted / draft_n.
Writes DIR/rows.jsonl, DIR/srv_<arm>_r<round>.log, DIR/summ.md; ends with === DEVBENCH DONE ===."""
import argparse, hashlib, json, math, os, random, signal, socket, statistics, subprocess, sys, time, urllib.request

WIN = os.name == "nt"
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
PORT = 18471
NOUT = int(os.environ.get("DEVB_NOUT", "256"))
GREEDY = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "chat_template_kwargs": {"enable_thinking": False}}
THINK = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "seed": 1234, "chat_template_kwargs": {"enable_thinking": True}}


def copy_text(seed=500, n_tok=3000):
    rnd = random.Random(seed)
    vocab = ("def class return import self value index buffer tensor layer expert cache prompt token decode result config device "
             "memory stream kernel batch offset length update check error state queue thread worker file path read write open close "
             "parse format string number list dict append extend sort filter map").split()
    out, chars, i = [], 0, 0
    while chars < n_tok * 3.1:
        i += 1
        f = "_".join(rnd.choice(vocab) for _ in range(2))
        line = "    def %s_%d(self, %s, %s):\n        return self.%s(%s) + %d\n" % (
            f, i, rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.randint(0, 9999))
        out.append(line); chars += len(line)
    return "File util.py:\nclass Util:\n" + "".join(out) + "\nRewrite util.py in full, adding a one-line docstring to every function."


PROMPTS = [
    ("story", "Write an original short story about a lighthouse keeper who finds a map in a bottle.", NOUT, GREEDY),
    ("explain", "Explain, step by step, how a hash map handles collisions. Compare separate chaining with open addressing and give "
                "a short Python example of each.", NOUT, GREEDY),
    ("copy", copy_text(), int(NOUT * 1.5), GREEDY),
    ("json", "Return only JSON, no prose: an array of 8 fictional employees, each with id, name, email, department, title, "
             "start_date (YYYY-MM-DD), salary (integer) and skills (array of 3 strings).", NOUT, GREEDY),
    ("think", "A farmer has 17 sheep. All but 9 run away, then he buys twice as many as remain and sells 5. How many sheep does he "
              "have, and how would the answer change if 'all but 9' meant 9 ran away?", NOUT, THINK),
]
FLAPPY = [("flappy1", "Create a Flappy Bird game in HTML", 2 * NOUT), ("flappy2", "Fix bugs", 2 * NOUT)]


def http(path, body=None, timeout=3600):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def chat(messages, max_tokens, samp):
    body = {"messages": messages, "max_tokens": max_tokens, "stream": False, "cache_prompt": True}
    body.update(samp)
    t0 = time.time(); j = http("/v1/chat/completions", body); wall = time.time() - t0
    m = (j.get("choices") or [{}])[0].get("message") or {}
    content = m.get("content") or ""; reasoning = m.get("reasoning_content") or ""
    t = j.get("timings") or {}; u = j.get("usage") or {}
    return {"dec": t.get("predicted_per_second"), "n": t.get("predicted_n") or u.get("completion_tokens"), "pp": t.get("prompt_per_second"),
            "n_prompt": t.get("prompt_n"), "n_cached": t.get("cache_n"), "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
            "wall": round(wall, 3), "sha": hashlib.sha1((reasoning + "\x00" + content).encode()).hexdigest()[:10],
            "head": (content or reasoning)[:160]}, content


def port_busy():
    s = socket.socket()
    try:
        s.settimeout(1); return s.connect_ex(("127.0.0.1", PORT)) == 0
    finally:
        s.close()


def kill(p, lf):
    if p.poll() is not None:
        return
    if WIN:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=lf, stderr=subprocess.STDOUT)
    else:
        try:
            os.killpg(p.pid, signal.SIGTERM); p.wait(30)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
    try:
        p.wait(60)
    except Exception:
        pass


def arms(a):
    np1 = ["-c", "32768", "-np", "1", "-fa", "on", "--jinja", "--host", "127.0.0.1", "--port", str(PORT)]
    st = ["-c", "131072", "-np", "4", "--kv-unified", "--fit", "on", "-fa", "on", "--no-context-shift", "--jinja", "--host",
          "127.0.0.1", "--port", str(PORT), "--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": true}']
    if a.dev != "metal":
        st += ["--ubatch-size", "1024", "--fit-target", "1216"]
    ex = a.extra.split() if a.extra else []
    mtp = lambda n: ["--spec-type", "draft-mtp", "--spec-draft-sampling", "probabilistic", "--spec-draft-n-max", str(n)]  # noqa: E731
    df = lambda n, ad=False: ["--spec-type", "draft-dflash", "--model-draft", a.draft, "--spec-draft-n-max", str(n)] + (  # noqa: E731
        ["--spec-draft-adaptive"] if ad else [])
    A = [("N0", a.model, np1, []), ("M2", a.model, np1, mtp(2)), ("M3", a.model, np1, mtp(3)), ("D3", a.model, np1, df(3)),
         ("D4", a.model, np1, df(4)), ("D5", a.model, np1, df(5)), ("D5A", a.model, np1, df(5, True)), ("AA-M2", a.model, np1, mtp(2)),
         ("S-M2", a.model, st, mtp(2)), ("S-M3", a.model, st, mtp(3)), ("S-D3", a.model, st, df(3)), ("S-D5", a.model, st, df(5))]
    if a.iq4:
        A += [("I-N0", a.iq4, np1, []), ("I-M2", a.iq4, np1, mtp(2)), ("I-M3", a.iq4, np1, mtp(3)), ("I-D3", a.iq4, np1, df(3)),
              ("I-D5", a.iq4, np1, df(5))]
    if a.arms:
        keep = a.arms.split(",")
        A = [x for x in A if x[0] in keep]
    return [{"name": n, "cmd": [a.bin, "-m", m] + base + ex + s} for n, m, base, s in A]


def launch(arm, rnd, out, rf, ready_s):
    base = {"arm": arm["name"], "round": rnd}
    if port_busy():
        time.sleep(20)
    logp = os.path.join(out, "srv_%s_r%d.log" % (arm["name"], rnd))
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    t0 = time.time()
    p = subprocess.Popen(arm["cmd"], stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    ok = False
    while time.time() - t0 < ready_s and p.poll() is None:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=5) as r:
                if r.status == 200:
                    ok = True; break
        except Exception:
            pass
        time.sleep(2)
    load_s = round(time.time() - t0, 1)
    if not ok:
        rf.write(json.dumps(dict(base, status="no_server", rc=p.poll(), load_s=load_s)) + "\n"); rf.flush()
        kill(p, lf); lf.close()
        print("  %s r%d: NO SERVER (rc %s) after %.0f s; log tail:" % (arm["name"], rnd, p.poll(), load_s), flush=True)
        try:
            print("    " + "\n    ".join(open(logp, encoding="utf-8", errors="replace").read().splitlines()[-6:]), flush=True)
        except Exception:
            pass
        return
    try:
        chat([{"role": "user", "content": "Say hello in five words."}], 16, GREEDY)  # warm-up
    except Exception as e:
        print("  warm-up error", e, flush=True)
    res = []
    for name, text, n, samp in PROMPTS:
        try:
            row, _ = chat([{"role": "user", "content": text}], n, samp)
            rf.write(json.dumps(dict(base, status="ok", prompt=name, load_s=load_s, **row)) + "\n"); res.append((name, row))
        except Exception as e:
            rf.write(json.dumps(dict(base, status="req_error", prompt=name, err=str(e)[:200], alive=p.poll() is None)) + "\n")
        rf.flush()
    msgs = []
    for name, text, n in FLAPPY:
        msgs.append({"role": "user", "content": text})
        try:
            row, content = chat(msgs, n, GREEDY)
            msgs.append({"role": "assistant", "content": content})
            rf.write(json.dumps(dict(base, status="ok", prompt=name, load_s=load_s, **row)) + "\n"); res.append((name, row))
        except Exception as e:
            rf.write(json.dumps(dict(base, status="req_error", prompt=name, err=str(e)[:200], alive=p.poll() is None)) + "\n")
            rf.flush(); break
        rf.flush()
    kill(p, lf); lf.close()
    print("  %s r%d load %.0fs: %s" % (arm["name"], rnd, load_s, " ".join(
        "%s=%.1f" % (k, r["dec"] or 0) for k, r in res)), flush=True)


ORDER = ["story", "explain", "copy", "json", "think", "flappy1", "flappy2"]


def geo(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def summ(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "rows.jsonl"), encoding="utf-8") if l.strip()]
    names = list(dict.fromkeys(r["arm"] for r in rows))
    med, L = {}, []
    L.append("| arm | " + " | ".join(ORDER) + " | geo vs N0 | geo vs M2 | fails |")
    L.append("|---" * (len(ORDER) + 4) + "|")
    for a in names:
        R = [r for r in rows if r["arm"] == a and r.get("status") == "ok" and r.get("dec")]
        med[a] = {}
        for p in ORDER:
            v = [r["dec"] for r in R if r["prompt"] == p]
            med[a][p] = (statistics.median(v), min(v), max(v), len(v)) if v else None
    ref = lambda b, a: geo([med[a][p][0] / med[b][p][0] for p in ORDER if med.get(b, {}).get(p) and med[a].get(p)])  # noqa: E731
    for a in names:
        cells = []
        for p in ORDER:
            m = med[a][p]
            if not m:
                cells.append("-"); continue
            R = [r for r in rows if r["arm"] == a and r.get("status") == "ok" and r["prompt"] == p]
            dn = sum(r.get("draft_n") or 0 for r in R); da = sum(r.get("draft_acc") or 0 for r in R)
            cells.append("%.1f [%.1f-%.1f]%s" % (m[0], m[1], m[2], (" (%.2f)" % (da / dn)) if dn else ""))
        g0 = ref("N0", a) if a[:2] != "I-" else ref("I-N0", a)
        g2 = ref("M2", a) if a[:2] != "I-" else ref("I-M2", a)
        fails = len([r for r in rows if r["arm"] == a and r.get("status") != "ok"])
        if a not in ("N0", "I-N0") and R and not sum(r.get("draft_n") or 0 for r in R):
            fails = "%d, NOT ENGAGED (draft_n 0)" % fails
        L.append("| %s | %s | %s | %s | %s |" % (a, " | ".join(cells), "%.3f" % g0 if g0 else "-", "%.3f" % g2 if g2 else "-", fails))
    # text identity across rounds (greedy prompts) and vs N0
    L.append("\nGreedy text sha (round 0) identical to N0 / to own other rounds, per arm:")
    for a in names:
        R = [r for r in rows if r["arm"] == a and r.get("status") == "ok" and r["prompt"] not in ("think",)]
        same_n0 = sum(1 for r in R if r["round"] == 0 and any(x["sha"] == r["sha"] for x in rows if x["arm"] == ("I-N0" if a[:2] == "I-" else "N0")
                                                                and x.get("round") == 0 and x.get("prompt") == r["prompt"]))
        stable = sum(1 for p in ORDER if len({r["sha"] for r in R if r["prompt"] == p}) == 1)
        L.append("- %s: vs N0 %d/%d, stable across rounds %d/%d" % (a, same_n0, len([r for r in R if r["round"] == 0]), stable, len(ORDER) - 1))
    s = "\n".join(L)
    open(os.path.join(out, "summ.md"), "w", encoding="utf-8").write(s + "\n")
    print(s, flush=True)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--bin", "--model", "--draft", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--iq4", default="")
    ap.add_argument("--dev", default="rocm")
    ap.add_argument("--extra", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default="")
    ap.add_argument("--ready-s", type=int, default=1800)
    ap.add_argument("--summ-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summ_only:
        summ(a.out); return
    try:
        h = subprocess.run([a.bin, "--help"], capture_output=True, text=True, timeout=120).stdout
    except Exception as e:
        h = "help failed %s" % e
    caps = {k: (k in h) for k in ("draft-dflash", "draft-mtp", "--spec-draft-adaptive", "--spec-draft-sampling", "--fit-target")}
    print("capabilities from --help:", json.dumps(caps), flush=True)
    A = arms(a)
    if not caps["--spec-draft-adaptive"]:
        A = [x for x in A if x["name"] != "D5A"]
    json.dump({"caps": caps, "arms": A, "nout": NOUT}, open(os.path.join(a.out, "plan.json"), "w"), indent=1)
    for x in A:
        print("argv %s: %s" % (x["name"], " ".join(x["cmd"])), flush=True)
    rf = open(os.path.join(a.out, "rows.jsonl"), "a", encoding="utf-8")
    for r in range(a.rounds):
        k = r % len(A)
        print("== round %d %s" % (r, time.strftime("%H:%M:%S")), flush=True)
        for arm in A[k:] + A[:k]:
            launch(arm, r, a.out, rf, a.ready_s)
    rf.close()
    summ(a.out)
    print("=== DEVBENCH DONE ===", flush=True)


if __name__ == "__main__":
    main()
