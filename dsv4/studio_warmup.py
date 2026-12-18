#!/usr/bin/env python3
"""Studio warm-up request (r14 gate harness rule). Reproduces Studio's LlamaCppBackend._warm_moe_cache body exactly
(studio/backend/core/inference/llama_cpp.py, unsloth main c1e748e7 / 948872af: POST {base}/completion, prompt =
_MOE_CACHE_WARMUP_PROMPT (~200 tokens), n_predict 1, temperature 0.0, cache_prompt false, stream false, timeout 60 s).
Send it after every server load, before the first timed request, to EVERY arm (base / cand / A/A / kill switch /
competitors) so ratios stay fair. Not counted in any metric.
usage: studio_warmup.py BASE_URL [--openai] [--timeout S] [--log FILE] [--api-key K]
  --openai: engines without llama-server's /completion get the same text via POST {base}/v1/completions
            (max_tokens 1, temperature 0). Prints and appends one line: `warmup: sent N tokens, t=X.XXs http=CODE ep=...`.
Exit 0 on HTTP 200, 1 otherwise (the cell should record the failure; Studio itself only logs it)."""
import json, sys, time, urllib.request

PROMPT = (
    "The history of the printing press shows how a single technical change can reshape a "
    "society. Before movable type, books were copied by hand, which made them rare, costly "
    "and often inconsistent. Once presses spread across European cities in the late fifteenth "
    "century, printers produced bibles, grammars, calendars, legal codes and pamphlets in "
    "large numbers. Literacy rose, scholars compared identical editions, and new ideas moved "
    "faster than any authority could control. Merchants used printed tables for prices and "
    "distances, while governments learned to publish laws and taxes in standard forms. The "
    "same pattern appears with later inventions such as the telegraph, the radio and the "
    "internet: a cheaper way to copy and send information changes who can learn, who can "
    "argue in public, and how quickly a mistake or a discovery travels. Summarize this "
    "paragraph in one sentence."
)


def main(a):
    if not a or a[0] in ("-h", "--help"):
        print(__doc__); return 2
    base = a[0].rstrip("/"); openai = "--openai" in a
    timeout = float(a[a.index("--timeout") + 1]) if "--timeout" in a else 60.0
    logf = a[a.index("--log") + 1] if "--log" in a else None
    key = a[a.index("--api-key") + 1] if "--api-key" in a else None
    if openai:
        url, body = base + "/v1/completions", {"prompt": PROMPT, "max_tokens": 1, "temperature": 0.0, "stream": False}
    else:
        url, body = base + "/completion", {"prompt": PROMPT, "n_predict": 1, "temperature": 0.0, "cache_prompt": False, "stream": False}
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    t0 = time.monotonic(); code, n = 0, -1
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers=h, method="POST"), timeout=timeout) as r:
            code = r.status; d = json.loads(r.read() or b"{}")
            n = d.get("tokens_evaluated") or (d.get("usage") or {}).get("prompt_tokens") or (d.get("timings") or {}).get("prompt_n") or -1
    except urllib.error.HTTPError as e:
        code = e.code
    except Exception as e:
        code = "ERR:" + type(e).__name__
    line = "warmup: sent %s tokens, t=%.2fs http=%s ep=%s ts=%s" % (n, time.monotonic() - t0, code, url.rsplit("/", 1)[-1], time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(line, flush=True)
    if logf:
        with open(logf, "a") as f:
            f.write(line + "\n")
    return 0 if code == 200 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
