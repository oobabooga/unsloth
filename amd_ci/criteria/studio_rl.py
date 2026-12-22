"""Studio training on gfx1151, base versus head. Pairs with probes/studio_rl_probe.py."""

TITLE = "Studio responses-only, parallel chat + training, GRPO / DPO / KTO on JSONL with late reasoning (gfx1151)"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
REASON = "HISTREASON"


def env_problems(o):
    if not o or o.get("_missing_output") or o.get("_parse_error"):
        return ["no usable observation"]
    out = [k + ": " + str(o[k])[:300] for k in ("torch_error", "studio_error") if o.get(k)]
    if not o.get("hip") or not o.get("gpu_available") or "gfx1151" not in str(o.get("arch")):
        out.append(f"not ROCm on gfx1151: hip={o.get('hip')} arch={o.get('arch')}")
    return out


def journey_problems(o):
    out, r, p = [], o.get("responses_only") or {}, o.get("parallel") or {}
    if r.get("phase") != "completed" or not r.get("finite") or len(r.get("losses") or []) < 5:
        out.append(f"responses-only run: {r.get('phase')} {r.get('error')} losses={r.get('losses')}")
    for k in ("streaming_refused", "masking_configured"):
        if not r.get(k):
            out.append(f"responses-only: {k} is false")
    if (r.get("adapter_bytes") or 0) < 4096:
        out.append("responses-only: no adapter saved")
    if p.get("error"):
        out.append(f"parallel: {p['error']}")
    for k in ("two_streams", "cancel_one", "train_live"):
        if not p.get(k):
            out.append(f"parallel: {k} is false")
    if p.get("chat_during_training") not in ("served", "refused_409"):
        out.append(f"parallel: chat during training {p.get('chat_during_training')}")
    if p.get("stop_phase") not in ("completed", "stopped", "idle"):
        out.append(f"parallel: stop ended in {p.get('stop_phase')}")
    return out


def rl_problems(o):
    out, m = [], o.get("mapping") or {}
    for k in ("grpo", "dpo", "kto"):
        t, x = o.get(k) or {}, m.get(k) or {}
        if t.get("phase") != "completed" or not t.get("finite") or len(t.get("losses") or []) < 2 or (t.get("adapter_bytes") or 0) < 4096:
            out.append(f"{k} run: {t.get('phase')} {str(t.get('error') or t.get('message'))[:200]} losses={t.get('losses')}")
        kept = (x.get("message") or x.get("reply") or {}).get("reasoning_content") or ""
        if REASON not in kept:
            out.append(f"{k} mapping: {x.get('error') or 'reasoning missing'}")
    return out


def gates(obs):
    out = []
    for n in ("base", "head"):
        e = env_problems(obs.get(n) or {})
        out.append((f"{n}: Studio started on ROCm gfx1151", not e, "; ".join(e) or "ok"))
    if not env_problems(obs.get("base") or {}):
        j = journey_problems(obs["base"])
        out.append(("base passes the responses-only and parallel steps", not j, "; ".join(j) or "ok"))
    return out


def table(obs):
    rows = ["| state | responses-only | parallel | GRPO | DPO | KTO | problems |", "|---|---|---|---|---|---|---|"]
    for n in ("base", "head", "merge"):
        o = obs.get(n)
        if o:
            c = [f"{(o.get(k) or {}).get('phase')} {(o.get(k) or {}).get('losses')}" for k in ("responses_only", "grpo", "dpo", "kto")]
            p = o.get("parallel") or {}
            par = f"streams={p.get('two_streams')} cancel={p.get('cancel_one')} chat={p.get('chat_during_training')}"
            probs = env_problems(o) + journey_problems(o) + rl_problems(o)
            rows.append(f"| {n} | {c[0]} | {par} | {c[1]} | {c[2]} | {c[3]} | {'; '.join(probs).replace('|', '/') or 'none'} |")
    return "\n".join(rows)


def _head(o):
    return env_problems(o) + journey_problems(o) + rl_problems(o)


def head_is_worse(base, head):
    p = _head(head)
    return bool(p), "; ".join(p) or "every step passes at head"


def state_is_fixed(name, o):
    p = _head(o)
    return not p, "; ".join(p)
