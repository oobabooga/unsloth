#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ink403.py: row 403, Inkling-2-Mini with its DSpark drafter on ROCm: verify steps on the dense attention instead of the banded kernel.
Published packages only (llama.cpp release b13171-mix-036ab38), no build, the arms differ by one environment variable. Python stdlib only.
phases: route (row 401, optional: what the installer picks on this machine), engage, bench, kld, judge

ARMS    S = what Studio starts today, S_aa = the same again, D8 = LLAMA_INKLING_DENSE_NMAX=8 (CUDA's value), D32 = 32 (what the Studio patch sets)
CELLS   short (story, no context), chat (3 turns), d16k (story after a 16K prompt), follow (a 20 token message on that chat), d48k (story after a 48K prompt, --deep)
MEASURE decode = milliseconds per draft step = decode time / (tokens - accepted draft tokens). It does not depend on which text the arm writes. tok/s is reported beside it.

THRESHOLDS, written before any run (12-22)
 VOID     S has no banded graph of 2 to 32 tokens after start (nothing to replace), or D32 still has one (the switch did not act), or a launch failed, or S and S_aa differ by more
          than 2.5% in the d16k step time.
 SPEED    PASS if D32's d16k step is >= 5% faster than S (geometric mean of S and S_aa) and the gain is above twice the S / S_aa difference, short and chat steps
          and the 16K prompt are not more than 1% slower, the follow-up message is not more than 2% slower, and the drafter's accepted share is within 3 points.
          D8 instead of D32 only if D32 is more than 1% behind D8 in any cell.
 REPEAT   the same request twice in one server gives the same text in D32 wherever it does in S.
 ACCURACY KLD against the CPU at 16K context (second half scored), micro-batch 3 = the verify step's size: mean(D32) <= 1.10 x max(mean(S, micro-batch 3),
          mean(S, micro-batch 512)), and same-top-token share not more than 0.3 points below the lower of those two. The second one is the kernel every prompt
          already runs on, so D32 may not be worse than what Studio ships for prompts. S and D32 must differ, else the switch did not act: VOID.
          FAIL here = ship only together with the fp32 value sum of row 385.
 needs a CPU with >= 6 cores; on a smaller machine the phase is reported as not run and the verdict stays open.
"""
import argparse, hashlib, json, math, os, re, statistics as st, subprocess, sys, time, traceback, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); T0 = time.time()
for _k in list(os.environ):
    if _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN") or _k.startswith(("LLAMA_", "GGML_")):
        os.environ.pop(_k)
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/app-b13171-mix-036ab38-linux-x64-rocm-%s.tar.gz"
PKG = {"gfx120X": "a8229513ae50b2ed8fd62f26c364d1b5104fe9d1ac5d9509e440605364105ac5", "gfx1151": "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b"}
HF = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/%s"
MODELS = [("Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17629760736),
          ("dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0", 503889952)]
# context and cache size as Studio starts them there: R9700 capture of 12-22, Strix Halo run of 12-17
HOSTS = {"gfx120X": ["-c", "355072", "--cache-ram", "19827"], "gfx1151": ["-c", "1048576", "--cache-ram", "8192"]}
ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--gfx", choices=sorted(PKG), default="gfx120X"); ap.add_argument("--match", default="", help="device name")
ap.add_argument("--phases", default="engage,bench,kld,judge"); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--deep", type=int, default=0, help="rounds that also run d48k")
ap.add_argument("--models", default="", help="folder that may hold the two model files"); ap.add_argument("--budget-min", type=float, default=120)
ap.add_argument("--port", type=int, default=18431)
ap.add_argument("--studio", default="", help="route phase: folder with base/ and head/ copies of studio/")
ap.add_argument("--dry-bin", default="", help="CPU dry run: folder with llama-server"); ap.add_argument("--dry-model", default=""); ap.add_argument("--dry-draft", default="")
a = ap.parse_args(); PORT = a.port
W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); DRY = bool(a.dry_bin)
S = {"void": [], "notes": [], "route": {}, "engage": {}, "bench": [], "kld": {}}
ARMS = [("S", {}), ("D8", {"LLAMA_INKLING_DENSE_NMAX": "8"}), ("S_aa", {}), ("D32", {"LLAMA_INKLING_DENSE_NMAX": "32"})]
if a.dry_bin:   # on the CPU the model takes the dense path by itself up to 8 tokens; 1 = what it does on ROCm
    ARMS[0][1]["LLAMA_INKLING_DENSE_NMAX"] = ARMS[2][1]["LLAMA_INKLING_DENSE_NMAX"] = "1"
CELLS = ("short", "chat", "d16k", "d48k"); STORY = ["a lighthouse keeper who finds a map", "two rival bakers", "an engineer who restores clocks", "a chess club in a small town"]


def log(*x):
    print("[%6.0f]" % (time.time() - T0), *x, flush=True)


def save():
    json.dump(S, open(O + "/ink403.json", "w"), indent=1)


def left():
    return a.budget_min - (time.time() - T0) / 60


def geo(v):
    v = [x for x in v if x]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def get(url, p, want, size=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for i in range(5):
        if os.path.exists(p) and (size is None or os.path.getsize(p) == size) and sha(p) == want:
            log("have", p); return p
        r = subprocess.run(["curl", "-sSfL", "--retry", "3"] + (["-C", "-"] if size and i < 3 else []) + ["-o", p, url], capture_output=True, text=True)
        log("download", os.path.basename(p), "rc", r.returncode, r.stderr[-200:].strip())
        if r.returncode:
            time.sleep(10)
    raise RuntimeError("cannot get " + p)


def setup():
    if DRY:
        return a.dry_bin, a.dry_model, a.dry_draft
    t = get(REL % a.gfx, W + "/dl/app.tgz", PKG[a.gfx]); d = W + "/bins"
    if not os.path.exists(d + "/llama-server"):
        os.makedirs(d, exist_ok=True); subprocess.run(["tar", "xzf", t, "-C", d], check=True)
    m = []
    for name, want, size in MODELS:
        p = os.path.join(a.models or W + "/m", name)
        m.append(get(HF % name, p, want, size))
    r = subprocess.run([d + "/llama-server", "--list-devices"], capture_output=True, text=True, env=env(d)); dv = re.findall(r"(ROCm\d+):\s*([^\n]+)", r.stdout + r.stderr)
    log("devices", dv)
    if len(dv) > 1:   # an integrated GPU beside the card: Studio pins one, so do we
        i = [k for k, x in enumerate(dv) if a.match and a.match.lower() in x[1].lower()]
        if len(i) != 1:
            raise RuntimeError("cannot pick one device: %s" % dv)
        os.environ["HIP_VISIBLE_DEVICES"] = str(i[0])
    elif not dv:
        raise RuntimeError("no ROCm device")
    S["device"] = [x[1] for x in dv]; return d, m[0], m[1]


def env(d, **kw):
    return dict(os.environ, LD_LIBRARY_PATH=d, GGML_CUDA_INPUT_BATCH="1", **kw)


def cores():
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        return min(os.cpu_count(), float("inf") if q == "max" else int(q) / int(p))
    except (OSError, ValueError):
        return os.cpu_count()


def http(path, body=None, t=1800):
    r = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read().decode("utf-8", "replace"))


def ask(msgs, n):
    j = http("/v1/chat/completions", {"messages": msgs, "max_tokens": max(4, n // 8) if DRY and n > 1 else n, "temperature": 0, "seed": 1, "stream": False, "chat_template_kwargs": {"enable_thinking": False}})
    t = j["timings"]; m = j["choices"][0]["message"]; txt = (m.get("reasoning_content") or "") + "\0" + (m.get("content") or "")
    n_, da, dn = t.get("predicted_n") or 0, t.get("draft_n_accepted") or 0, t.get("draft_n") or 0
    return {"step": t["predicted_ms"] / (n_ - da) if n_ > da else None, "tps": t.get("predicted_per_second"), "n": n_, "da": da, "dn": dn, "pp": t.get("prompt_per_second"),
            "pn": t.get("prompt_n"), "pms": t.get("prompt_ms"), "sha": hashlib.sha1(txt.encode()).hexdigest()[:12], "content": m.get("content") or ""}


class Server:
    def __init__(self, P, name, extra_env, tag, extra=()):
        d, model, draft = P; self.log = "%s/srv_%s_%s.log" % (O, name, tag); self.f = open(self.log, "w"); t = time.time()
        c = [d + "/llama-server", "-m", model, "--host", "127.0.0.1", "--port", str(PORT), "--parallel", "4", "--flash-attn", "on", "--no-context-shift"]
        c += (["-c", "4096", "--cache-ram", "0"] if DRY else HOSTS[a.gfx] + ["-ngl", "-1"]) + ["--fit", "off", "--metrics", "--kv-unified", "--jinja", "--verbosity", "4"]
        c += ["--model-draft", draft, "--spec-type", "draft-dspark", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "64"] if draft else []
        c += ["--chat-template-kwargs", '{"reasoning_effort": "high"}', "--ctx-checkpoints", "9", "--load-mode", "none" if not DRY else "mmap", "--threads", "4" if DRY else "16"] + list(extra)
        self.p = subprocess.Popen(c, stdout=self.f, stderr=subprocess.STDOUT, env=env(d, **extra_env)); self.ok = False
        while time.time() - t < 1200 and self.p.poll() is None:
            try:
                self.ok = http("/health", t=5).get("status") == "ok"
            except Exception:  # noqa: BLE001
                self.ok = False
            if self.ok:
                break
            time.sleep(1)
        self.load_s = round(time.time() - t, 1); self.ready_at = os.path.getsize(self.log)

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(60)
        except subprocess.TimeoutExpired:
            self.p.kill(); self.p.wait()
        self.f.close()


WIKI = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()


def cut(i, n):   # about n tokens of article text, another start for every i
    return WIKI[(150000 * i) % 900000:][:n * 4 // (150 if DRY else 1)]


def story(r):
    return "Write an original story of about 600 words about %s. Do not quote any text above." % STORY[r % 4]


def route():
    """Row 401: which package the installer picks on this very machine, before and after the patch. Reads the release list, downloads nothing, starts nothing."""
    for t in ("base", "head"):
        e = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_") and k not in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}; row = {}
        for sw in ("", "1", "0"):
            r = subprocess.run([sys.executable, os.path.join(a.studio, t, "studio", "install_llama_prebuilt.py"), "--resolve-prebuilt", "latest", "--output-format", "json"],
                               capture_output=True, text=True, timeout=600, env=dict(e, **({"UNSLOTH_RDNA4_VULKAN": sw} if sw else {})))
            js = [x for x in r.stdout.splitlines() if x.startswith("{")]; j = json.loads(js[-1]) if js else {}
            row["UNSLOTH_RDNA4_VULKAN=" + (sw or "unset")] = "%s %s" % (j.get("install_kind"), j.get("asset")) if j else "rc %s %s" % (r.returncode, r.stderr[-300:])
        S["route"][t] = row; log("ROUTE", t, json.dumps(row))
    b, h = (S["route"][t]["UNSLOTH_RDNA4_VULKAN=unset"] for t in ("base", "head"))
    S["route"]["verdict"] = "PASS" if "vulkan" in b and "rocm" in h and "vulkan" in S["route"]["head"]["UNSLOTH_RDNA4_VULKAN=1"] else "FAIL"; log("ROUTE", S["route"]["verdict"]); save()


def engage(P):
    """Counts the graphs of 2 to 32 tokens built after the server is ready: banded (their padded inputs) or dense (GGML_SCHED_DEBUG=2 prints every new graph). Untimed."""
    for name, e in (ARMS[0], ARMS[3]):
        s = Server(P, "engage", dict(e, GGML_SCHED_DEBUG="2"), name, ["--verbosity", "5"]); row = {"ok": s.ok}
        if s.ok:
            r = ask([{"role": "user", "content": cut(5, 1024) + "\n\n" + story(0)}], 48); row.update(draft_steps=r["n"] - r["da"], drafted=r["dn"])
        s.stop(); kinds = {"banded": 0, "dense": 0}; cur = None

        def count(c):   # the drafter's own graphs hold neither input
            if c:
                kinds["banded" if "banded" in c else "dense"] += 1
        with open(s.log, errors="replace") as f:
            f.seek(s.ready_at)
            for ln in f:
                if "SPLIT #0" in ln:
                    count(cur); cur = set()
                if cur is not None and "attn_inp_" in ln:
                    if "attn_inp_k_pos" in ln or "attn_inp_rel_shift" in ln:
                        cur.add("banded")
                    elif "attn_inp_rel_pos" in ln:
                        cur.add("dense")
        count(cur); row.update(kinds); S["engage"][name] = row; log("ENGAGE", name, row)
        if s.ok:
            os.remove(s.log)   # about 1 MB per graph
    g = S["engage"]
    if not all(x["ok"] and x.get("drafted") for x in g.values()):
        S["void"].append("engage: a launch failed or drafted nothing")
    elif not g["S"]["banded"]:
        S["void"].append("engage: S runs no banded graph")
    elif g["D32"]["banded"]:
        S["void"].append("engage: D32 still runs %d banded graphs" % g["D32"]["banded"])
    save()


def bench(P):
    for r in range(a.rounds):
        for name, e in ARMS[r % 4:] + ARMS[:r % 4]:
            if left() < (0 if DRY else 8):
                S["void"].append("time: %s round %d not run" % (name, r)); save(); continue
            s = Server(P, name, e, "r%d" % r); row = {"arm": name, "round": r, "ok": s.ok, "load_s": s.load_s}
            try:
                if s.ok:
                    ask([{"role": "user", "content": cut(5, 8192) + "\n\nReply with one word."}], 1)   # the first long prompt after a start is never measured
                    row["short"] = ask([{"role": "user", "content": story(r)}], 256); row["short_again"] = ask([{"role": "user", "content": story(r)}], 256)
                    h, v = [], []
                    for q in ("Explain how a hash map handles collisions, with a short Python example.", "Now make the example thread safe and explain the cost.", "Summarize the trade-offs in five bullet points."):
                        h.append({"role": "user", "content": q}); x = ask(h, 160); h.append({"role": "assistant", "content": x["content"]}); v.append(x)
                    row["chat"] = dict(v[0], step=sum(x["step"] * (x["n"] - x["da"]) for x in v) / sum(x["n"] - x["da"] for x in v), n=sum(x["n"] for x in v), da=sum(x["da"] for x in v),
                                       dn=sum(x["dn"] for x in v), tps=st.median(x["tps"] for x in v), sha="-".join(x["sha"] for x in v))
                    h = [{"role": "user", "content": cut(r, 16384) + "\n\n" + story(r)}]; row["d16k"] = x = ask(h, 256)
                    h += [{"role": "assistant", "content": x["content"]}, {"role": "user", "content": "Now give the story a better title and explain it in one sentence."}]; row["follow"] = ask(h, 48)
                    if r < a.deep:
                        row["d48k"] = ask([{"role": "user", "content": cut(r + 2, 49152) + "\n\n" + story(r + 1)}], 256)
            except Exception as x:  # noqa: BLE001
                row["ok"] = False; row["error"] = str(x)[:300]
            s.stop(); row["rc"] = s.p.returncode; t = open(s.log, errors="replace").read(); row["device"] = "ROCm0" in t
            if not row["ok"] or not (row["device"] or DRY):
                S["void"].append("launch %s round %d: %s" % (name, r, row.get("error") or "not ready or not on ROCm"))
            S["bench"].append(row); save()
            log("%-4s r%d" % (name, r), " ".join("%s %.2f ms/step %.1f tok/s" % (c, row[c]["step"], row[c]["tps"]) for c in CELLS if row.get(c)),
                "follow %.0f ms (%s tokens)" % (row["follow"]["pms"], row["follow"]["pn"]) if row.get("follow") else "", "" if row["ok"] else "FAILED " + row.get("error", ""))


def kld(P):
    n = cores()
    if n < 6 and not DRY:
        S["notes"].append("kld not run: %.1f CPU cores, the reference needs >= 6" % n); log(S["notes"][-1]); save(); return
    d, model, _ = P; txt = W + "/kld.txt"; open(txt, "w").write(WIKI[300000:300000 + (6000 if DRY else 400000)]); ref = W + "/ref.bin"; ctx = "256" if DRY else "16384"
    base = ["-m", model, "-f", txt, "-fa", "on", "-c", ctx, "-b", "512", "--chunks", "1" if DRY else "2", "--kl-divergence-base", ref, "-t", "4" if DRY else str(int(min(n, 16)))]

    def run(tag, args, e):
        r = subprocess.run([d + "/llama-perplexity"] + args, capture_output=True, text=True, env=env(d, **e)); t = r.stdout + r.stderr; open(O + "/kld_%s.log" % tag, "w").write(t[-200000:]); return r.returncode, t
    rc, t = run("ref", base + ["-ub", "512", "-dev", "none", "-ngl", "0", "--no-op-offload"], {}); log("KLD reference rc", rc)
    if rc:
        S["void"].append("kld: reference failed"); save(); return
    num = lambda p, t: float((re.findall(p, t) or ["nan"])[-1])  # noqa: E731
    for tag, ub, e in (("S ub3", "3", {}), ("D32 ub3", "3", ARMS[3][1]), ("S ub512", "512", {})):
        rc, t = run(tag.replace(" ", "_"), base + ["-ub", ub, "--kl-divergence"] + (["-ngl", "0"] if DRY else ["-ngl", "99"]), e)
        S["kld"][tag] = {"rc": rc, "mean": num(r"Mean\s+KLD:\s*(-?[\d.]+)", t), "p99": num(r"99\.0%\s+KLD:\s*(-?[\d.]+)", t), "max": num(r"Maximum KLD:\s*([\d.]+)", t), "top1": num(r"Same top p:\s*([\d.]+)", t)}
        log("KLD", tag, S["kld"][tag]); save()
    os.remove(ref)
    if all(S["kld"]["S ub3"][k] == S["kld"]["D32 ub3"][k] for k in ("mean", "p99", "max")) and not DRY:
        S["void"].append("kld: S and D32 are identical at micro-batch 3, the switch did not act")
    save()


def judge(s):
    """Prints the table and the verdict. Works on a saved ink403.json too (judge403.py)."""
    B = s["bench"]; pick = lambda arm, c, k: [r[c][k] for r in B if r["arm"] == arm and r.get(c) and r[c].get(k)]  # noqa: E731
    T, why, L = {}, [], ["# Row 403: Inkling-2-Mini draft steps on ROCm, %s" % ", ".join(s.get("device") or ["dry run"]), ""]
    for c, k, up in [("short", "step", 0), ("chat", "step", 0), ("d16k", "step", 0), ("d48k", "step", 0), ("d16k", "pp", 1), ("follow", "pms", 0)]:
        m = {n: st.median(pick(n, c, k)) for n in ("S", "S_aa", "D8", "D32") if pick(n, c, k)}
        if len(m) == 4:
            b = math.sqrt(m["S"] * m["S_aa"]); g = lambda n: (m[n] / b if up else b / m[n]) - 1  # noqa: E731
            T[c + " " + k] = {"median": m, "aa": abs(m["S_aa"] / m["S"] - 1), "D8": g("D8"), "D32": g("D32")}
    L += ["| cell | S | S again | D8 | D32 | D8 gain | D32 gain | S / S again |", "|---|---|---|---|---|---|---|---|"]
    L += ["| %s | %s | %+.1f%% | %+.1f%% | %.1f%% |" % (c, " | ".join("%.2f" % t["median"][n] for n in ("S", "S_aa", "D8", "D32")), 100 * t["D8"], 100 * t["D32"], 100 * t["aa"]) for c, t in T.items()]
    L += ["", "step = ms per draft step, pp = prompt tok/s, pms = ms until the follow-up message is read. Gains: positive = faster.", ""]
    L += ["| tok/s | " + " | ".join(n for n, _ in ARMS) + " |", "|---|---|---|---|---|"] + ["| %s | %s |" % (c, " | ".join("%.1f" % st.median(pick(n, c, "tps")) if pick(n, c, "tps") else "-" for n, _ in ARMS)) for c in CELLS if pick("S", c, "tps")]
    void = list(s["void"]); acc = lambda n: sum(sum(pick(n, c, "da")) for c in CELLS) / max(1, sum(sum(pick(n, c, "dn")) for c in CELLS))  # noqa: E731
    share = {n: round(100 * acc(n), 1) for n, _ in ARMS}; L += ["", "accepted draft tokens, percent: " + json.dumps(share)]
    x = T.get("d16k step")
    if not x:
        void.append("no complete d16k cell")
    elif x["aa"] > 0.025:
        void.append("noise: S and S_aa differ by %.1f%%" % (100 * x["aa"]))
    else:
        if x["D32"] < 0.05 or x["D32"] <= 2 * x["aa"]:
            why.append("d16k step gain %.1f%%" % (100 * x["D32"]))
        why += ["%s %.1f%%" % (c, 100 * T[c]["D32"]) for c, lim in (("short step", -0.01), ("chat step", -0.01), ("d16k pp", -0.01), ("follow pms", -0.02)) if c in T and T[c]["D32"] < lim]
        if abs(share["D32"] - (share["S"] + share["S_aa"]) / 2) > 3:
            why.append("accepted share moved")
        behind = [c for c, t in T.items() if t["D32"] < t["D8"] - 0.01]; L += ["", "D32 behind D8 by more than 1%: " + (", ".join(behind) or "nowhere")]
    rep = {n: [bool(r.get("short")) and r["short"]["sha"] == r["short_again"]["sha"] for r in B if r["arm"] == n] for n, _ in ARMS}
    same = [r1["short"]["sha"] == r2["short"]["sha"] for r1 in B for r2 in B if r1["arm"] == "S" and r2["arm"] == "D32" and r1["round"] == r2["round"] and r1.get("short") and r2.get("short")]
    L += ["same request twice, same text: " + json.dumps(rep), "S and D32 write the same short story: %d of %d" % (sum(same), len(same))]
    if sum(rep["D32"]) < min(sum(rep["S"]), sum(rep["S_aa"])):
        why.append("D32 does not repeat its own text")
    k = s["kld"]; ks = "KLD NOT RUN"
    if len(k) == 3 and all(v["rc"] == 0 and v["mean"] == v["mean"] for v in k.values()):
        a_, b_, d_ = k["S ub3"], k["S ub512"], k["D32 ub3"]
        ks = "KLD PASS" if d_["mean"] <= 1.10 * max(a_["mean"], b_["mean"]) and d_["top1"] >= min(a_["top1"], b_["top1"]) - 0.3 else "KLD FAIL (only with the fp32 sum of row 385)"
    v = "VOID: " + "; ".join(void) if void else ("SPEED PASS" if not why else "SPEED FAIL: " + ", ".join(why)) + ", " + ks
    L[1:1] = ["", "**%s**" % v]; L += ["", "KLD against the CPU, 16K context: " + json.dumps(k), "graphs after start: " + json.dumps(s["engage"]), "installer (row 401): " + json.dumps(s["route"]), "notes: " + json.dumps(s["notes"]), "void: " + json.dumps(void)]
    return v, "\n".join(L) + "\n"


def main():
    ph = a.phases.split(",")
    try:
        if "route" in ph:
            route()
        if {"engage", "bench", "kld"} & set(ph):
            P = setup(); S["cores"] = cores(); save()
            for n, f in (("engage", engage), ("bench", bench), ("kld", kld)):
                if n in ph and not (n != "engage" and any(x.startswith("engage") for x in S["void"])):   # a switch that does not act: stop early
                    f(P)
    except Exception:  # noqa: BLE001
        S["void"].append(traceback.format_exc()[-1000:]); log(S["void"][-1])
    save()
    if "judge" in ph:
        v, t = judge(S); open(O + "/SUMMARY.md", "w").write(t); log("VERDICT", v); print(t)


if __name__ == "__main__":
    main()
