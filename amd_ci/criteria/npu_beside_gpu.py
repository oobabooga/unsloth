#!/usr/bin/env python3
"""Criteria (#23749): under Keep multiple models loaded = Always, an NPU model and a GGUF on the GPU
stay loaded together in either order. Base refuses (or unloads one); head keeps both and both answer."""

from __future__ import annotations

TITLE = "NPU model beside a GGUF on the GPU (Keep multiple models loaded = Always)"
MODE = "differential"
NEEDS = ["gpu", "nvidia", "multi_gpu"]
SCENARIOS = ("gguf_then_npu", "npu_then_gguf")


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_") and isinstance(v, dict)}


def _both_kept(sc: dict, npu_model: str) -> bool:
    ids = [i for i in sc.get("after_second") or [] if isinstance(i, str)]
    npu = [i for i in ids if i.startswith("lemonade:")]
    gguf = [i for i in ids if "Qwen3-0.6B-GGUF" in i]
    chats = sc.get("chats") or {}
    return (
        sc.get("second_load") == 200
        and bool(npu) and bool(gguf)
        and all(chats.get(i, {}).get("status") == 200 for i in npu + gguf)
    )


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    states = _states(obs)
    out = []
    for name, o in states.items():
        det = (o.get("npu") or {}).get("detect") or {}
        out.append((f"{name}: NPU present", bool(det.get("present")), str(det)[:300]))
        out.append((f"{name}: Studio started and logged in",
                    bool(o.get("studio_up")) and o.get("login") == 200,
                    f"up={o.get('studio_up')} login={o.get('login')}"))
        out.append((f"{name}: NPU runtime enabled", (o.get("npu_enable") or {}).get("status") == 200,
                    str(o.get("npu_enable"))[:400]))
        for sc in SCENARIOS:
            first = (o.get(sc) or {}).get("first_load")
            out.append((f"{name}: {sc} first load succeeded", first == 200, str(first)))
    return out


def table(obs: dict) -> str:
    rows = ["| state | scenario | second load | loaded after | chats |", "|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        for sc in SCENARIOS:
            s = o.get(sc) or {}
            chats = ", ".join(f"{m}={c.get('status')}" for m, c in (s.get("chats") or {}).items())
            detail = f" ({s.get('second_detail')[:160]})" if s.get("second_detail") else ""
            rows.append(f"| {name} | {sc} | {s.get('second_load')}{detail} | "
                        f"{s.get('after_second')} | {chats} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> tuple[bool, str]:
    kept = [sc for sc in SCENARIOS if _both_kept(base.get(sc) or {}, base.get("npu_model") or "")]
    return (len(kept) < len(SCENARIOS), f"both kept in: {kept or 'none'}")


def head_is_fixed(head: dict) -> tuple[bool, str]:
    kept = [sc for sc in SCENARIOS if _both_kept(head.get(sc) or {}, head.get("npu_model") or "")]
    return (len(kept) == len(SCENARIOS), f"both kept in: {kept or 'none'}")
