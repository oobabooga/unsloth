#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Greedy vs sampled DFlash2 drafts for Muse Glimmer 1.5 on one llama-server build. Stdlib only."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REL = "b13171-mix-036ab38"
HF = "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/"
MODEL, DRAFT = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
FLAG = ["--spec-draft-sampling", "probabilistic"]
NGRAM = ["--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64"]
CODE = '''def load_rows(path):
    f = open(path)
    rows = []
    for line in f.readlines():
        parts = line.split(",")
        rows.append({"id": int(parts[0]), "name": parts[1], "score": float(parts[2])})
    return rows

def mean_score(rows):
    total = 0
    for r in rows:
        total += r["score"]
    return total / len(rows)
'''
FACTS = " ".join(f"Entry {i}: the {w} station recorded {i * 37 % 91} visitors and closed at {i % 12 + 1} pm."
                 for i, w in enumerate(["harbor", "museum", "library", "garden", "theatre", "market"] * 40))
TOOL = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                        "required": ["city"]}}}]
U = lambda t: [{"role": "user", "content": t}]
PROMPTS = [
    ("chat", U("What are some good ways to spend a rainy Sunday at home with two kids?"), None),
    ("chat", U("I keep waking up tired even after eight hours. What could be going on?"), None),
    ("code", U("Write a Python class for an LRU cache with a time-to-live per entry, plus three unit tests."), None),
    ("code", U("Write a TypeScript function that debounces async calls and returns the latest result."), None),
    ("story", U("Write a short story about a lighthouse keeper who finds a message in a bottle."), None),
    ("explain", U("Explain how a heat pump can move more energy than it uses, with a simple example."), None),
    ("edit", U("Return this file with type hints and a context manager for the file, nothing else:\n```python\n" + CODE + "```"), None),
    ("follow_up", U("What is a mutex?") + [{"role": "assistant", "content": "A mutex is a lock that lets one thread at a time enter a critical section."},
                                         {"role": "user", "content": "How is it different from a semaphore? Show both in Python."}], None),
    ("long_context", U(FACTS + "\n\nSummarise the pattern in these entries and list the five busiest stations."), None),
    ("tools", U("What's the weather in Lisbon and in Oslo, in celsius? Use the tool."), TOOL),
]


def fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents = True, exist_ok = True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers = {"User-Agent": "bench"})
            if "huggingface.co" in url and os.environ.get("HF_TOKEN"):
                req.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
            t0 = time.time()
            with urllib.request.urlopen(req, timeout = 120) as r, open(tmp, "wb") as f:
                want = int(r.headers.get("Content-Length") or 0)
                shutil.copyfileobj(r, f, 8 << 20)
            if want and tmp.stat().st_size != want:
                raise OSError(f"short read {tmp.stat().st_size} of {want}")
            tmp.replace(dest)
            print(f"fetched {dest.name} {dest.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f}s", flush = True)
            return dest
        except OSError as e:
            print("fetch retry", dest.name, repr(e)[:200], flush = True)
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"could not fetch {url}")


def bundle(asset: str, cache: Path) -> Path:
    out = cache / asset
    if not (out / ".done").exists():
        arc = fetch(f"https://github.com/unslothai/llama.cpp/releases/download/{REL}/app-{REL}-linux-x64-{asset}.tar.gz",
                    cache / f"{asset}.tar.gz")
        out.mkdir(parents = True, exist_ok = True)
        with tarfile.open(arc) as t:
            t.extractall(out, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        (out / ".done").write_text("")
        arc.unlink()
    return next(p for p in out.rglob("llama-server") if p.is_file())


def torch_libs() -> str:
    dirs = []
    for root in {Path(p) for p in sys.path if p.endswith("site-packages")}:
        dirs += [str(p) for p in root.glob("nvidia/*/lib")] + [str(p) for p in root.glob("torch/lib")]
    return ":".join(dirs + ["/usr/local/cuda/lib64"])


class Server:
    def __init__(self, exe: Path, model: Path, draft: Path, spec: list[str], ctx: int, log: Path, env: dict | None = None):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.cmd = [str(exe), "-m", str(model), "--model-draft", str(draft), "--host", "127.0.0.1", "--port", str(self.port),
                    "-c", str(ctx), "-np", "1", "-ngl", "999", "-ngld", "999", "-fa", "on", "--fit", "off", "--jinja", "-lv", "4", *spec]
        self.log = log
        e = dict(os.environ, **(env or {}))
        e["LD_LIBRARY_PATH"] = f"{exe.parent}:{torch_libs()}:{e.get('LD_LIBRARY_PATH', '')}"
        self.f = open(log, "w")
        self.p = subprocess.Popen(self.cmd, stdout = self.f, stderr = subprocess.STDOUT, env = e, cwd = str(exe.parent))
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.p.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout = 2) as r:
                    if r.status == 200:
                        self.load_s = round(time.time() - t0, 1)
                        return
            except OSError:
                pass
            time.sleep(0.5)
        self.stop()
        print("\n".join(log.read_text(errors = "replace").splitlines()[-40:]), flush = True)
        raise SystemExit(f"server did not start: {' '.join(self.cmd)}")

    def ask(self, messages, tools, seed, temp, n):
        body = {"messages": messages, "max_tokens": n, "temperature": temp, "top_p": 0.95, "top_k": 64, "min_p": 0.0,
                "seed": seed, "cache_prompt": False, "timings_per_token": False}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout = 900) as r:
            d = json.loads(r.read())
        m, t = d["choices"][0]["message"], d["timings"]
        text = json.dumps([m.get("reasoning_content"), m.get("content"), [c["function"] for c in m.get("tool_calls") or []]])
        return {"n": t["predicted_n"], "ms": t["predicted_ms"], "pp_ms": t["prompt_ms"], "pp_n": t["prompt_n"],
                "drafted": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0), "text": text}

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(20)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.f.close()

    def facts(self) -> dict:
        s = self.log.read_text(errors = "replace")
        return {"buffers": sorted(set(re.findall(r"(\S+) model buffer size", s))),
                "drafters": sorted(set(re.findall(r"adding speculative implementation '([^']+)'", s))),
                "restores": s.count("restore checkpoint"), "aborts": s.count("GGML_ABORT") + s.count("GGML_ASSERT")}


def run_arm(exe, model, draft, spec, ctx, log, seeds, n, temp = 1.0, env = None, repeat = False):
    s = Server(exe, model, draft, spec, ctx, log, env)
    rows = []
    try:
        s.ask(PROMPTS[0][1], None, 1, temp, 32)
        for seed in seeds:
            for i, (kind, msgs, tools) in enumerate(PROMPTS):
                rows.append({"kind": kind, "i": i, "seed": seed, **s.ask(msgs, tools, seed, temp, n)})
        same = None
        if repeat:
            same = [s.ask(PROMPTS[i][1], PROMPTS[i][2], 7, temp, 96)["text"] == s.ask(PROMPTS[i][1], PROMPTS[i][2], 7, temp, 96)["text"]
                    for i in (0, 2, 5)]
    finally:
        s.stop()
    return rows, {"load_s": s.load_s, "same_seed_same_text": same, **s.facts()}


def tps(rows):
    return 1000 * sum(r["n"] for r in rows) / sum(r["ms"] for r in rows)


def per_check(rows):
    n = sum(r["n"] for r in rows)
    return n / max(1, n - sum(r["accepted"] for r in rows))


def paired(a, b, boot = 2000):
    """Ratio of per-prompt speeds b/a, prompts resampled; both lists hold the same (round, prompt, seed) keys."""
    cl: dict = {}
    for x, y in zip(a, b):
        assert (x["i"], x["seed"], x["round"]) == (y["i"], y["seed"], y["round"])
        cl.setdefault(x["i"], []).append((x, y))
    stat = lambda ks: tps([y for k in ks for _, y in cl[k]]) / tps([x for k in ks for x, _ in cl[k]]) - 1
    keys, rng = list(cl), random.Random(0)
    d = sorted(stat([rng.choice(keys) for _ in keys]) for _ in range(boot))
    return [round(100 * v, 2) for v in (stat(keys), d[int(0.025 * boot)], d[int(0.975 * boot)])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default = "cuda12-portable")
    ap.add_argument("--rounds", type = int, default = 3)
    ap.add_argument("--n", type = int, default = 384)
    ap.add_argument("--ctx", type = int, default = 16384)
    ap.add_argument("--n-max", type = int, default = 7)
    ap.add_argument("--no-ngram", action = "store_true")
    ap.add_argument("--cache", type = Path, default = Path("dflash_ab_cache"))
    ap.add_argument("--out", type = Path, default = Path("dflash_ab.json"))
    a = ap.parse_args()
    print(subprocess.run("nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv", shell = True,
                         capture_output = True, text = True).stdout, flush = True)
    exe, model, draft = bundle(a.asset, a.cache), fetch(HF + MODEL, a.cache / MODEL), fetch(HF + DRAFT, a.cache / DRAFT)
    base = ["--spec-type", "draft-dflash" if a.no_ngram else "ngram-mod,draft-dflash", "--spec-draft-n-max", str(a.n_max),
            *([] if a.no_ngram else NGRAM)]
    arms = {"today": base, "sampled": base + FLAG, "today_again": base}
    rows, info = {k: [] for k in arms}, {}
    logs = a.out.parent / "server_logs"
    logs.mkdir(parents = True, exist_ok = True)

    def save(**extra):
        a.out.write_text(json.dumps({"asset": a.asset, "spec": arms, "info": info, "rows": rows, **extra}, indent = 1))

    for r in range(a.rounds):
        order = list(arms)
        order = order[r % 3:] + order[:r % 3]
        for arm in order:
            got, inf = run_arm(exe, model, draft, arms[arm], a.ctx, logs / f"{arm}_{r}.log", (11, 12), a.n, repeat = r == 0)
            rows[arm] += [{**g, "round": r} for g in got]
            info[f"{arm}_{r}"] = inf
            print(f"round {r} {arm}: {tps(got):.1f} tok/s, {per_check(got):.3f} tokens per check, {json.dumps(inf)}", flush = True)
            save()
    zero = {}
    for arm in ("today", "sampled"):
        got, _ = run_arm(exe, model, draft, arms[arm], a.ctx, logs / f"{arm}_t0.log", (11,), 192, temp = 0.0)
        zero[arm] = got
    summary = {
        "tok_s": {k: round(tps(v), 1) for k, v in rows.items()},
        "tokens_per_check": {k: round(per_check(v), 3) for k, v in rows.items()},
        "sampled_vs_today_pct": paired(rows["today"], rows["sampled"]),
        "again_vs_today_pct": paired(rows["today"], rows["today_again"]),
        "by_kind": {k: [round(tps([x for x in rows[m] if x["kind"] == k]), 1) for m in ("today", "sampled")] for k in dict.fromkeys(p[0] for p in PROMPTS)},
        "t0_same_text": f"{sum(x['text'] == y['text'] for x, y in zip(zero['today'], zero['sampled']))}/{len(PROMPTS)}",
        "t0_tok_s": {k: round(tps(v), 1) for k, v in zero.items()},
        "tools_calls_ok": {m: f"{sum('get_weather' in x['text'] for x in rows[m] if x['kind'] == 'tools')}/{sum(x['kind'] == 'tools' for x in rows[m])}" for m in rows},
    }
    save(zero = zero, summary = summary)
    print("SUMMARY " + json.dumps(summary, indent = 1), flush = True)


if __name__ == "__main__":
    main()
