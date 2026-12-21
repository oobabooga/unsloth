# SPDX-License-Identifier: AGPL-3.0-only
# Greedy chat decode against a running llama-server: the GGUF's own chat template (/apply-template), then /completion
# with temp 0 / top_k 1, return_tokens, top-2 probs per step. Two passes per prompt: natural stop and ignore_eos.
# usage: chat.py PORT OUT.json
import json, sys, urllib.request

PROMPTS = [
    "Explain in three sentences why the sky is blue, then list the first five prime numbers.",
    "Write a short Python function that returns the n-th Fibonacci number iteratively, and explain its time complexity.",
    "Summarize the causes of the French Revolution in one paragraph of about 120 words.",
]
port, out = sys.argv[1], sys.argv[2]


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode("utf-8"))


res = []
for i, p in enumerate(PROMPTS):
    tmpl = post("/apply-template", {"messages": [{"role": "user", "content": p}]})["prompt"]
    for ign in (False, True):
        r = post("/completion", {"prompt": tmpl, "n_predict": 192, "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False,
                                 "return_tokens": True, "ignore_eos": ign, "n_probs": 2})
        probs = []
        for step in r.get("completion_probabilities", []):
            top = step.get("top_logprobs") or step.get("top_probs") or step.get("probs") or []
            probs.append([(t.get("id"), t.get("token"), t.get("logprob", t.get("prob"))) for t in top])
        res.append({"prompt": i, "ignore_eos": ign, "template_prompt": tmpl, "content": r.get("content", ""),
                    "tokens": r.get("tokens", []), "n_decoded": r.get("tokens_predicted"), "stop_type": r.get("stop_type"),
                    "top2": probs})
with open(out, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False)
print("chat ok", [(x["prompt"], x["ignore_eos"], x["n_decoded"], x["stop_type"]) for x in res])
