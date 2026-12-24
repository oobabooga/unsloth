#!/usr/bin/env python3
"""Criteria for probes/r21c_probe.py: with a LoRA the change reads the ready-made INT8 file and fetches no 16-bit image model; Qwen-Image-2.1 pictures equal main's."""
TITLE = "A LoRA goes onto the ready-made INT8 file on Radeon, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _runs(obs): return {x["arm"]: x.get("steps") or {} for x in (obs.get("head") or {}).get("runs") or []}
def _px(s, n): return (s.get(n) or {}).get("px")


def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); f = lambda a: ((q.get(a) or {}).get("load_lora") or {}).get("transformer_files")
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("main fetches the 16-bit model", bool(f("qB1")), str(f("qB1")))]


def head_is_worse(base, head):
    q = _runs({"head": head}); why = []; H, B = q.get("qH1") or {}, q.get("qB1") or {}
    why += [f"{a} {n}: {v['error'][:200]}" for a, s in q.items() for n, v in s.items() if v.get("error")]
    why += [f"{a} fetched a 16-bit image model" for a in ("qH1",) if ((q.get(a) or {}).get("load_lora") or {}).get("transformer_files")]
    why += [f"qwen {n} differs from main" for n in ("lora_a", "lora_b", "lora_c", "lora_d", "lora04_a", "off_a", "off_b", "back_a", "plain_a") if not _px(H, n) or _px(H, n) != _px(B, n)]
    why += [f"{a}: weight 0 is not the model without a LoRA" for a in ("qH1", "kH1") if _px(q.get(a) or {}, "off_a") != _px(q.get(a) or {}, "plain_a")]
    return bool(why), "; ".join(why) or "reads the ready-made file, same Qwen-Image-2.1 pictures as main"


def table(obs):
    q = _runs(obs); names = []; [names.append(n) for s in q.values() for n in s if n not in names]; out = ["| step | " + " | ".join(q) + " |", "|---|" + "---|" * len(q)]
    cell = lambda v: "-" if v is None else (f"{v.get('s')} s " + (v.get("error", "")[:160] or v.get("px") or f"{v.get('transformer_quant') or '16-bit'} {v.get('offload_policy') or ''} hub {v.get('hub_gb')} GB")).replace("|", "/")
    return "\n".join(out + [f"| {n} | " + " | ".join(cell(s.get(n)) for s in q.values()) + " |" for n in names])
