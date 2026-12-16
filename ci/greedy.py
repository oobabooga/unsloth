#!/usr/bin/env python3
"""Greedy checks against llama-server for llama.cpp #240 (stdlib only).

  mtp    : HEAD, MTP off vs on, 3 prompts per length, byte-identical text + acceptance
  needle : BASE vs HEAD, passphrase at 10/50/90% depth, found + base/head md5
"""
import argparse, hashlib, json, os, subprocess, sys, time, urllib.request

PORT = 18240


def post(path, body, timeout=7200):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start(binary, args, log):
    f = open(log, "w")
    p = subprocess.Popen([binary, "--port", str(PORT), "--host", "127.0.0.1"] + args, stdout=f, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 1800:
        if p.poll() is not None:
            return p, False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return p, True
        except Exception:
            pass
        time.sleep(3)
    return p, False


def stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(120)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    time.sleep(5)


def corpus_tokens(corpus, n_chars):
    with open(corpus, encoding="utf-8", errors="replace") as f:
        text = f.read(n_chars)
    return post("/tokenize", {"content": text})["tokens"]


def gen(prompt_tokens, n_predict):
    r = post("/completion", {"prompt": prompt_tokens, "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
                              "seed": 42, "cache_prompt": False, "ignore_eos": True, "return_tokens": True})
    t = r.get("timings", {})
    return {"text": r["content"], "tokens": r.get("tokens", []), "md5": hashlib.md5(r["content"].encode()).hexdigest(),
            "prompt_n": t.get("prompt_n"), "prompt_tps": t.get("prompt_per_second"),
            "gen_n": t.get("predicted_n"), "gen_tps": t.get("predicted_per_second"),
            "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted")}


def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def cmd_mtp(a):
    lengths = [int(x) for x in a.lengths.split(",")]
    common = a.server_args.split()
    arms = {"off": common, "on": common + a.mtp_args.split()}
    res = {}
    prompts = None
    for arm, args in arms.items():
        p, ok = start(a.bin, args, f"{a.out}/server-mtp-{arm}.log")
        if not ok:
            print(f"server mtp={arm} failed to start, see server-mtp-{arm}.log", flush=True)
            res[arm] = None
            stop(p)
            continue
        if prompts is None:
            toks = corpus_tokens(a.corpus, a.corpus_chars)
            suffix = post("/tokenize", {"content": "\n\nQuestion: Summarize the text above in detail, then continue it.\nAnswer:"})["tokens"]
            prompts = {}
            for L in lengths:
                for k in range(3):
                    off = k * (L + 1000)
                    body = toks[off: off + L - len(suffix)]
                    if len(body) < L - len(suffix):
                        print(f"corpus too short for L={L} k={k}", flush=True)
                        continue
                    prompts[f"{L}-p{k}"] = body + suffix
        res[arm] = {}
        for name, pt in prompts.items():
            t0 = time.time()
            try:
                res[arm][name] = gen(pt, a.n_predict)
            except Exception as e:
                res[arm][name] = {"error": repr(e)}
            r = res[arm][name]
            print(f"mtp={arm} {name} prompt={len(pt)} md5={r.get('md5')} gen_tps={r.get('gen_tps')} "
                  f"draft={r.get('draft_n_accepted')}/{r.get('draft_n')} ({time.time()-t0:.0f}s)", flush=True)
        stop(p)
    rows = []
    for name in (prompts or {}):
        off, on = (res.get("off") or {}).get(name, {}), (res.get("on") or {}).get(name, {})
        same = off.get("md5") is not None and off.get("md5") == on.get("md5")
        row = {"case": name, "md5_off": off.get("md5"), "md5_on": on.get("md5"), "identical": same,
               "accept": (on["draft_n_accepted"] / on["draft_n"]) if on.get("draft_n") else None,
               "draft_n": on.get("draft_n"), "draft_n_accepted": on.get("draft_n_accepted"),
               "tps_off": off.get("gen_tps"), "tps_on": on.get("gen_tps")}
        if not same and off.get("tokens") and on.get("tokens"):
            i = first_div(off["tokens"], on["tokens"])
            row["first_div_token"] = i
            if i is not None:
                row["div_off"] = off["tokens"][i:i + 5]
                row["div_on"] = on["tokens"][i:i + 5]
                row["text_before_div"] = post_detok(a, off["tokens"][max(0, i - 20):i])
        rows.append(row)
    json.dump({"rows": rows, "raw": res}, open(f"{a.out}/mtp.json", "w"), indent=1)
    print("\n| case | md5 MTP off | md5 MTP on | identical | acceptance | tok/s off | tok/s on | first divergence |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        acc = f"{100*r['accept']:.1f}% ({r['draft_n_accepted']}/{r['draft_n']})" if r["accept"] is not None else "-"
        print(f"| {r['case']} | {r['md5_off']} | {r['md5_on']} | {'yes' if r['identical'] else 'NO'} | {acc} | "
              f"{fmt(r['tps_off'])} | {fmt(r['tps_on'])} | {r.get('first_div_token', '-')} |")


def post_detok(a, toks):
    return None  # server is down by now; tokens are in mtp.json, detokenize offline if needed


def fmt(x):
    return f"{x:.1f}" if isinstance(x, (int, float)) else "-"


NEEDLE = "The secret passphrase is violet-otter-4729-quasar."
KEY = "violet-otter-4729-quasar"


def cmd_needle(a):
    lengths = [int(x) for x in a.lengths.split(",")]
    depths = [0.1, 0.5, 0.9]
    out = {}
    for build, binary in (("base", a.base_bin), ("head", a.bin)):
        p, ok = start(binary, a.server_args.split(), f"{a.out}/server-needle-{build}.log")
        if not ok:
            print(f"server {build} failed to start", flush=True)
            stop(p)
            continue
        toks = corpus_tokens(a.corpus, a.corpus_chars)
        nt = post("/tokenize", {"content": " " + NEEDLE + " "})["tokens"]
        q = post("/tokenize", {"content": "\n\nQuestion: What is the secret passphrase stated in the text above?\nAnswer: The secret passphrase is"})["tokens"]
        out[build] = {}
        for L in lengths:
            hay = toks[: L - len(nt) - len(q) - 64]
            for d in depths:
                pos = int(len(hay) * d)
                prompt = hay[:pos] + nt + hay[pos:] + q
                try:
                    r = gen(prompt, 32)
                    r["found"] = KEY in r["text"].replace(" ", "")
                except Exception as e:
                    r = {"error": repr(e), "found": False}
                out[build][f"{L}@{int(d*100)}%"] = r
                print(f"{build} L={L} depth={int(d*100)}% prompt={len(prompt)} found={r['found']} md5={r.get('md5')} "
                      f"text={r.get('text','')[:80]!r}", flush=True)
        stop(p)
    json.dump(out, open(f"{a.out}/needle.json", "w"), indent=1)
    print("\n| case | base found | head found | base md5 | head md5 | base == head |")
    print("|---|---|---|---|---|---|")
    keys = list((out.get("head") or out.get("base") or {}).keys())
    for k in keys:
        b, h = (out.get("base") or {}).get(k, {}), (out.get("head") or {}).get(k, {})
        print(f"| {k} | {b.get('found')} | {h.get('found')} | {b.get('md5')} | {h.get('md5')} | "
              f"{'yes' if b.get('md5') and b.get('md5') == h.get('md5') else 'NO'} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mtp", "needle"])
    ap.add_argument("--bin", required=True)
    ap.add_argument("--base-bin")
    ap.add_argument("--server-args", required=True)
    ap.add_argument("--mtp-args", default="")
    ap.add_argument("--lengths", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--corpus-chars", type=int, default=3_500_000)
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"mtp": cmd_mtp, "needle": cmd_needle}[a.mode](a)


if __name__ == "__main__":
    main()
