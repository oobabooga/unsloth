#!/usr/bin/env python3
"""mtpbench.py: MTP draft-depth sweep for llama-server (standard library only; Linux, macOS, Windows).

  mtpbench.py run PLAN.json OUTDIR [--rounds N] [--only a,b] [--round0 R]
  mtpbench.py summ OUTDIR [--md]          per-arm table (median of rounds) -> stdout

plan = {"rounds": 3, "arms": [{"name": "n2", "cmd": [...llama-server argv...], "env": {...}, "port": 18431,
                               "sampling": "t06" | "t10" | "greedy", "ready_s": 900}]}
Arms rotate per round (round r starts at arm r mod n); each launch is a fresh server killed by its process group.
Per launch: one warm-up request (not scored), then 6 prompts at depth 0 (2 chat, 2 code, 2 reasoning) and one at ~16K tokens of
context (fill16k.txt beside this script), each streaming up to 512 tokens. Seeds are fixed per (round, prompt), the same for every
arm. Client clock: ttft = first streamed token, decode = (n - 1) / (t_last - t_first). Server: timings.predicted_per_second,
draft_n / draft_n_accepted, and from the server log (needs --verbosity 4) the per-request 'mean len' and 'acc per pos' lines.
Rows -> OUTDIR/rows.jsonl, server logs OUTDIR/srv_<arm>_r<round>.log."""
import hashlib, json, os, re, signal, statistics, subprocess, sys, threading, time, urllib.request
WIN = os.name == "nt"
HERE = os.path.dirname(os.path.abspath(__file__))
N_OUT = int(os.environ.get("MTPB_NOUT", "512"))

PROMPTS = [
    ("chat1", "I'm planning a two-week trip to Japan in late autumn with my partner. We like food, hiking and small towns more than big "
              "cities. Suggest a day-by-day itinerary with transport between stops, and explain why you picked each place."),
    ("chat2", "Write a friendly but firm email to my landlord explaining that the heating has been broken for ten days, listing what "
              "I've already tried, and asking for a repair date. Then give me three tips for following up if they don't reply."),
    ("code1", "Write a Python module that implements an LRU cache with a time-to-live per entry, thread-safe, with get, put, delete and "
              "a background cleanup thread. Include type hints, docstrings and a short pytest test file."),
    ("code2", "In TypeScript, write a small Express REST API for a todo list backed by SQLite: create, list with pagination, update, "
              "delete, input validation, and error handling middleware. Show the full code with brief comments."),
    ("reason1", "A farmer has 3 fields. The first yields 20% more wheat per hectare than the second, the third yields 15% less than the "
                "first. The fields are 12, 18 and 10 hectares and the total harvest is 1,284 tonnes. How many tonnes per hectare does each "
                "field yield? Solve step by step and check the answer."),
    ("reason2", "Prove that the sum of the first n odd numbers is n squared, first by induction and then with a geometric argument. "
                "Then use the result to find how many odd numbers starting from 1 sum to 7,225."),
]
STORY = "Write an original story of about 800 words about a lighthouse keeper who finds a map in a bottle. Do not quote or summarise any text above."
ALLPROMPTS = list(PROMPTS)
D16K_TAILS = [STORY,
    "Write a detailed technical explanation, about 800 words, of how a Fresnel lighthouse lens focuses light, for a high-school audience. Do not quote or summarise any text above.",
    "Write a Python command-line inventory manager with add, remove, search and CSV export, with comments and a short usage example. Do not quote or summarise any text above.",
    "Solve step by step: a train leaves a station at 9:40 at 72 km/h; a second train leaves the same station at 10:15 at 96 km/h on a parallel track. When and how far from the station does the second train catch up? Then generalise the method. Do not quote or summarise any text above."]
N_D16K = 1
SAMPLING = {
    "t06": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0},
    "t10": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0},
    "greedy": {"temperature": 0.0, "top_k": 1, "top_p": 1.0},
}
RE_ACC = re.compile(r"draft acceptance = (\S+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*(\S+)")
RE_POS = re.compile(r"acc per pos = \(([^)]*)\)")


def chat(port, messages, max_tokens, body_extra):
    body = {"messages": messages, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    body.update(body_extra)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; chunks = 0; text = []; usage = timings = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            d = ln[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except Exception:
                continue
            if j.get("usage"):
                usage = j["usage"]
            if j.get("timings"):
                timings = j["timings"]
            for c in j.get("choices") or []:
                de = c.get("delta") or {}
                s = (de.get("content") or "") + (de.get("reasoning_content") or "")
                if s:
                    now = time.time()
                    t_first = t_first or now
                    t_last = now; chunks += 1; text.append(s)
    t_end = time.time()
    txt = "".join(text)
    n = (usage or {}).get("completion_tokens") or chunks
    dec = (n - 1) / (t_last - t_first) if (t_first and t_last and t_last > t_first and n > 1) else None
    row = {"ttft": round((t_first or t_end) - t0, 4), "n": n, "n_prompt": (usage or {}).get("prompt_tokens"),
           "dec": round(dec, 3) if dec else None, "dec_s": round(t_last - t_first, 4) if dec else None, "wall": round(t_end - t0, 3),
           "sha": hashlib.sha1(txt.encode()).hexdigest()[:10], "text": txt[:6000]}
    if timings:
        row.update(srv_dec=timings.get("predicted_per_second"), srv_pp=timings.get("prompt_per_second"),
                   srv_n=timings.get("predicted_n"), draft_n=timings.get("draft_n"), draft_acc=timings.get("draft_n_accepted"))
    return row


def health(port):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def kill(p, lf):
    if WIN:
        if p.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=lf, stderr=subprocess.STDOUT)
        return
    try:
        os.killpg(p.pid, signal.SIGTERM); p.wait(30)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass


def parse_log(path):
    """per finished request, in order: (ratio, accepted, generated, mean_len, [acc per pos])"""
    out = []
    try:
        lines = open(path, errors="replace").read().splitlines()
    except Exception:
        return out
    for i, l in enumerate(lines):
        m = RE_ACC.search(l)
        if m:
            pos = None
            for l2 in lines[i + 1:i + 4]:
                m2 = RE_POS.search(l2)
                if m2:
                    pos = [float(x) for x in m2.group(1).split(",") if x.strip()]
                    break
            out.append((float(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4)), pos))
    return out


def launch(arm, out, rnd, rows_f, fill):
    log = os.path.join(out, "srv_%s_r%d.log" % (arm["name"], rnd))
    env = dict(os.environ); env.update({k: str(v) for k, v in (arm.get("env") or {}).items()})
    port = arm.get("port", 18431)
    lf = open(log, "w")
    t0 = time.time()
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    base = {"arm": arm["name"], "round": rnd, "sampling": arm.get("sampling", "t06")}
    try:
        p = subprocess.Popen(arm["cmd"], stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=arm.get("cwd"), **kw)
    except Exception as e:
        rows_f.write(json.dumps(dict(base, status="no_server", err=str(e)[:300])) + "\n"); rows_f.flush(); lf.close()
        return
    ok = False
    while time.time() - t0 < arm.get("ready_s", 900):
        if p.poll() is not None:
            break
        if health(port):
            ok = True; break
        time.sleep(1)
    load_s = round(time.time() - t0, 1)
    rows = []
    if not ok:
        rows_f.write(json.dumps(dict(base, status="no_server", rc=p.poll(), load_s=load_s)) + "\n"); rows_f.flush()
    else:
        samp = dict(SAMPLING[arm.get("sampling", "t06")])
        try:
            chat(port, [{"role": "user", "content": "Say hello in five words."}], 16, dict(samp, seed=7))
        except Exception as e:
            print("warmup failed", arm["name"], e, flush=True)
        jobs = [(k, [{"role": "user", "content": t}]) for k, t in PROMPTS]
        for j, tail in enumerate(D16K_TAILS[:N_D16K]):
            jobs.append(("d16k" if j == 0 else "d16k_%d" % j, [{"role": "user", "content": fill + "\n\n" + tail}]))
        for i, (k, msgs) in enumerate(jobs):
            try:
                row = chat(port, msgs, N_OUT, dict(samp, seed=1000 * rnd + i + 1))
                rows.append(dict(base, status="ok", prompt=k, load_s=load_s, **row))
            except Exception as e:
                rows.append(dict(base, status="req_error", prompt=k, err=str(e)[:300], alive=p.poll() is None))
                if p.poll() is not None:
                    break
    time.sleep(1.0)
    kill(p, lf)
    if arm.get("stop"):
        subprocess.run(arm["stop"], env=env, timeout=120, stdout=lf, stderr=subprocess.STDOUT)
    lf.close()
    acc = parse_log(log)
    # the warm-up request is the first acceptance line when drafting is on
    if acc and len(acc) == len([r for r in rows if r["status"] == "ok"]) + 1:
        acc = acc[1:]
    ok_rows = [r for r in rows if r["status"] == "ok"]
    if len(acc) == len(ok_rows):
        for r, a in zip(ok_rows, acc):
            r.update(acc_ratio=a[0], acc_tok=a[1], gen_tok=a[2], mean_len=a[3], acc_pos=a[4])
    elif acc:
        for r in ok_rows:
            r["acc_unmatched"] = len(acc)
    for r in rows:
        rows_f.write(json.dumps(r) + "\n")
    rows_f.flush()
    time.sleep(3)


def run(plan_path, out, only=None, rounds=None, round0=None):
    plan = json.load(open(plan_path))
    arms = [a for a in plan["arms"] if not only or a["name"] in only]
    fill = open(os.path.join(HERE, "fill16k.txt"), encoding="utf-8").read()
    os.makedirs(out, exist_ok=True)
    rf = open(os.path.join(out, "rows.jsonl"), "a")
    n = rounds or plan.get("rounds", 3)
    r0 = plan.get("round0", 0) if round0 is None else round0
    for r in range(r0, r0 + n):
        order = arms[r % len(arms):] + arms[:r % len(arms)]
        for a in order:
            if r - r0 >= a.get("max_rounds", 99):
                continue
            print(time.strftime("%H:%M:%S"), "round", r, "arm", a["name"], flush=True)
            launch(a, out, r, rf, fill)
    print("=== MTPBENCH DONE ===", flush=True)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summ(out, md=False):
    rows = [json.loads(l) for l in open(os.path.join(out, "rows.jsonl")) if l.strip()]
    arms = []
    for r in rows:
        if r["arm"] not in arms:
            arms.append(r["arm"])
    res = {}
    for a in arms:
        R = [r for r in rows if r["arm"] == a and r.get("status") == "ok"]
        bad = len([r for r in rows if r["arm"] == a and r.get("status") != "ok"])
        per_round = {}
        for r in R:
            per_round.setdefault(r["round"], []).append(r)
        d0 = []; d16 = []; t0 = []; t16 = []
        for rr in per_round.values():
            x = [r for r in rr if not r["prompt"].startswith("d16k") and r.get("dec_s")]
            if x:
                d0.append(sum(r["n"] - 1 for r in x) / sum(r["dec_s"] for r in x))
                t0.append(statistics.median(r["ttft"] for r in x))
            y = [r for r in rr if r["prompt"].startswith("d16k") and r.get("dec_s")]
            if y:
                d16.append(sum(r["n"] - 1 for r in y) / sum(r["dec_s"] for r in y)); t16.append(y[0]["ttft"])
        # acceptance, window-weighted over every request (d0 and d16k separately)
        def accum(sel):
            steps = acc = 0; pos = []
            for r in sel:
                if r.get("mean_len") and r["mean_len"] > 1.0 and r.get("acc_tok"):
                    s = r["acc_tok"] / (r["mean_len"] - 1.0)
                elif r.get("gen_tok"):
                    s = None
                else:
                    continue
                if s is None:
                    continue
                steps += s; acc += r["acc_tok"]
                for i, v in enumerate(r.get("acc_pos") or []):
                    while len(pos) <= i:
                        pos.append(0.0)
                    pos[i] += v * s
            if not steps:
                return None, None
            return round(1.0 + acc / steps, 3), [round(p / steps, 3) for p in pos]
        ml0, pos0 = accum([r for r in R if not r["prompt"].startswith("d16k")])
        ml16, pos16 = accum([r for r in R if r["prompt"].startswith("d16k")])
        res[a] = {"rounds": len(per_round), "fail": bad, "d0": med(d0), "d0_all": [round(v, 2) for v in d0], "d16k": med(d16),
                  "d16k_all": [round(v, 2) for v in d16], "ttft0": med(t0), "ttft16k": med(t16), "mean_len0": ml0, "pos0": pos0,
                  "mean_len16k": ml16, "pos16k": pos16, "n_prompt16k": med([r.get("n_prompt") for r in R if r["prompt"] == "d16k"]),
                  "n_out": med([r["n"] for r in R])}
    if md:
        print("| arm | d0 tok/s med [rounds] | d16K tok/s med [rounds] | TTFT d0 / 16K s | mean len d0 / 16K | acc/pos d0 | fails |")
        print("|---|---|---|---|---|---|---|")
        for a, v in res.items():
            f = lambda x, d=1: ("%.*f" % (d, x)) if isinstance(x, (int, float)) else "-"  # noqa: E731
            print("| %s | %s %s | %s %s | %s / %s | %s / %s | %s | %d |" % (
                a, f(v["d0"]), v["d0_all"], f(v["d16k"]), v["d16k_all"], f(v["ttft0"], 2), f(v["ttft16k"], 2),
                f(v["mean_len0"], 2), f(v["mean_len16k"], 2), "/".join("%.2f" % p for p in (v["pos0"] or [])), v["fail"]))
    else:
        print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        only = a[a.index("--only") + 1].split(",") if "--only" in a else None
        rounds = int(a[a.index("--rounds") + 1]) if "--rounds" in a else None
        r0 = int(a[a.index("--round0") + 1]) if "--round0" in a else None
        run(a[1], a[2], only, rounds, r0)
    elif a[0] == "summ":
        summ(a[1], "--md" in a)
