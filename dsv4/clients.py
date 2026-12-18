#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Client side of the DeepSeek V4 KV-preemption GPU check (bundle 9, 5090 big-RAM).

Subcommands (all talk to one running llama-server at --url):
  prompts  --out P.json [--n 100000]        two deterministic prompts (A, B) of exactly n tokens, tokenized by the server
  solo     --prompts P.json --which A|B --out R.json [--n-predict 2048]
  pair     --prompts P.json --out R.json [--n-predict 2048]   A and B at the same time (two threads)
  decode   --out R.json [--reps 1]          single user, short prompt, 512 greedy tokens: decode tok/s

Every request is greedy (top_k 1, temperature 0, fixed seed), ignore_eos, cache_prompt false, and asks for the
generated token ids, so two runs compare token for token. Each result keeps the HTTP status, the error body, the
token ids, the server timings and the `preempt` block llama-server adds when it parked the request.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request

WORDS = ("harbor lantern ledger copper orchard meridian quarry tundra vessel cipher willow basalt falcon prism "
         "saddle thistle beacon cobalt drift ember glacier hollow ivory juniper kestrel lattice marble nectar "
         "opal pewter quiver rustle sable timber umber velvet wharf yarrow zephyr anvil bramble cinder dune").split()


def post(url: str, path: str, body: dict, timeout: float = 7200.0) -> tuple[int, dict]:
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw.decode(errors="replace")[:2000]}


def text_for(seed: int, n_words: int) -> str:
    rng = random.Random(seed)
    out = []
    for i in range(n_words):
        out.append(rng.choice(WORDS))
        if i % 17 == 16:
            out.append(f"(entry {i // 17}, seed {seed}).\n")
    return " ".join(out)


def cmd_prompts(a) -> int:
    res = {}
    for name, seed in (("A", 11), ("B", 29)):
        n_words = int(a.n * 0.9)
        while True:
            st, body = post(a.url, "/tokenize", {"content": text_for(seed, n_words), "add_special": True})
            if st != 200:
                print(f"tokenize failed: {st} {body}", file=sys.stderr)
                return 1
            toks = body["tokens"]
            if len(toks) >= a.n:
                break
            n_words = int(n_words * (a.n / max(len(toks), 1)) * 1.05) + 100
        res[name] = toks[: a.n]
        print(f"prompt {name}: {len(res[name])} tokens")
    json.dump(res, open(a.out, "w"))
    return 0


def complete(url: str, prompt, n_predict: int) -> dict:
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0,
            "seed": 1234, "ignore_eos": True, "cache_prompt": False, "return_tokens": True, "stream": False}
    t0 = time.time()
    st, r = post(url, "/completion", body)
    return {"status": st, "wall_s": round(time.time() - t0, 2), "tokens": r.get("tokens"), "content": r.get("content"),
            "timings": r.get("timings"), "preempt": r.get("preempt"), "error": None if st == 200 else r,
            "t_start": t0}


def cmd_solo(a) -> int:
    p = json.load(open(a.prompts))[a.which]
    r = complete(a.url, p, a.n_predict)
    r["which"] = a.which
    json.dump(r, open(a.out, "w"))
    print(f"solo {a.which}: HTTP {r['status']}, {len(r['tokens'] or [])} tokens, {r['wall_s']} s, timings {r['timings']}")
    return 0 if r["status"] == 200 else 1


def cmd_pair(a) -> int:
    ps = json.load(open(a.prompts))
    out = {}

    def run(name):
        out[name] = complete(a.url, ps[name], a.n_predict)

    ths = [threading.Thread(target=run, args=(n,)) for n in ("A", "B")]
    for t in ths:
        t.start()
        time.sleep(a.stagger)
    for t in ths:
        t.join()
    json.dump(out, open(a.out, "w"))
    for n in ("A", "B"):
        r = out[n]
        print(f"pair {n}: HTTP {r['status']}, {len(r['tokens'] or [])} tokens, {r['wall_s']} s, preempt {r['preempt']}"
              + (f", error {json.dumps(r['error'])[:300]}" if r["error"] else ""))
    return 0 if all(out[n]["status"] == 200 for n in out) else 1


def cmd_decode(a) -> int:
    prompt = text_for(7, 380)  # about 512 tokens
    res = []
    for _ in range(a.reps):
        r = complete(a.url, prompt, 512)
        res.append({"status": r["status"], "tps": (r["timings"] or {}).get("predicted_per_second"),
                    "pp_tps": (r["timings"] or {}).get("prompt_per_second"), "tokens": r["tokens"]})
        print(f"decode: HTTP {r['status']}, {res[-1]['tps']} tok/s")
    json.dump(res, open(a.out, "w"))
    return 0 if all(x["status"] == 200 for x in res) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:18431")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prompts"); s.add_argument("--out", required=True); s.add_argument("--n", type=int, default=100000)
    s = sub.add_parser("solo"); s.add_argument("--prompts", required=True); s.add_argument("--which", required=True)
    s.add_argument("--out", required=True); s.add_argument("--n-predict", type=int, default=2048)
    s = sub.add_parser("pair"); s.add_argument("--prompts", required=True); s.add_argument("--out", required=True)
    s.add_argument("--n-predict", type=int, default=2048); s.add_argument("--stagger", type=float, default=0.5)
    s = sub.add_parser("decode"); s.add_argument("--out", required=True); s.add_argument("--reps", type=int, default=1)
    a = ap.parse_args()
    return {"prompts": cmd_prompts, "solo": cmd_solo, "pair": cmd_pair, "decode": cmd_decode}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
