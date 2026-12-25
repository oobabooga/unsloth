#!/usr/bin/env python3
"""Criteria for probes/media_delete_guard_probe.py: once a load was accepted, no delete may succeed until the
unload, on base and on head alike; after the unload the delete must work."""
from __future__ import annotations

TITLE = "Delete and cache clear while an image or video model loads, renders and unloads"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
HELD = ("loading", "loaded", "generating")


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def problems(o: dict) -> list[str]:
    bad = []
    for kind, r in (o.get("runs") or {}).items():
        if r.get("error"):
            bad.append(f"{kind}: {r['error'][:160]}")
            continue
        if r.get("cold") != [False, False]:
            bad.append(f"{kind}: cold status {r.get('cold')}")
        if not r.get("loaded"):
            bad.append(f"{kind}: did not load ({r.get('load')}, {r.get('load_error')})")
        for ph in HELD:
            for answer, n in ((r.get("delete") or {}).get(ph) or {}).items():
                if not answer.startswith("400"):
                    bad.append(f"{kind}: {n} delete(s) while {ph} answered {answer[:80]}")
        if not (r.get("delete") or {}).get("loading"):
            bad.append(f"{kind}: no delete was asked while loading")
        if not r.get("clear_refused"):
            bad.append(f"{kind}: no cache clear was refused")
        if kind == "image" and r.get("generate") != "200":
            bad.append(f"{kind}: the render answered {r.get('generate')}")
        if r.get("files_left"):
            bad.append(f"{kind}: the model could not be deleted after the unload")
    if set(o.get("runs") or {}) != {"image", "video"}:
        bad.append("a run is missing")
    return bad


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: torch sees the AMD GPU", str(o.get("gpu", "")).endswith("True"), str(o.get("gpu"))))
        devs = [r.get("device") for r in (o.get("runs") or {}).values()]
        out.append((f"{name}: both models were on the GPU", all(str(d).startswith("cuda") for d in devs) and len(devs) == 2,
                    str(devs)))
    base = _states(obs).get("base") or {}
    out.append(("base: the guards hold", not problems(base), "; ".join(problems(base))[:300] or "ok"))
    return out


def table(obs: dict) -> str:
    rows = ["| state | model | device | load | deletes refused (loading / loaded / rendering) | clears refused | after unload |",
            "|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        for kind, r in (o.get("runs") or {}).items():
            d = r.get("delete") or {}
            n = " / ".join(str(sum(v for a, v in (d.get(p) or {}).items() if a.startswith("400"))) for p in HELD)
            rows.append(f"| {name} | {kind} | {r.get('device')} | {r.get('load_end')} in {r.get('load_s')} s | {n} | "
                        f"{r.get('clear_refused')} | {'deleted' if not r.get('files_left') else 'still there'} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    bad = problems(head)
    return (True, "; ".join(bad)) if bad else (False, "no delete or clear got through while a model was loading or loaded")
