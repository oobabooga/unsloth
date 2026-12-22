import json


def arm(obs, state, name):
    return ((obs.get(state) or {}).get("arms") or {}).get(name) or {}


def shas(r):
    return [c.get("sha") for c in r.get("clips") or []]


def table(obs):
    L = ["| state | arm | verdict | gate | load s | clips | state | held |", "|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for n, r in ((obs.get(st) or {}).get("arms") or {}).items():
            L.append(f"| {st} | {n} | {r.get('verdict')} | {str(r.get('gate'))[:120]} | {r.get('load_s')} | {json.dumps(r.get('clips'))} | {json.dumps(r.get('state'))} | {r.get('held')} |")
    for st in ("base", "head"):
        for n, r in ((obs.get(st) or {}).get("arms") or {}).items():
            L.append(f"\n{st} {n}: memory {json.dumps(r.get('memory'))}; gtt {json.dumps(r.get('gtt_charge_check'))}; error {str(r.get('load_error') or r.get('error') or r.get('why'))[:600]}; peaks {json.dumps(r.get('peaks'))}; keylines {json.dumps(r.get('keylines'))}")
    return "\n".join(L)
