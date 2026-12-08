#!/usr/bin/env python3
"""G927-F1: LoRA on an FP8 block checkpoint never finishes a step on gfx1151 (torchao's autotuned block GEMM compiles
emulated fp8 kernels for every new row count); the fix routes such GEMMs to dequant + 16-bit matmul."""
import math

TITLE = "FP8 checkpoint LoRA on gfx1151 (no fp8 matrix cores): base hangs in the block GEMM autotuner, head trains"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "exclusive_gpu"]


def _c(o):
    return (o or {}).get("cell") or {}


def gates(obs):
    out = []
    for st in ("base", "head"):
        c = _c(obs.get(st))
        out.append((f"{st}: probe ran", bool(obs.get(st)), str((obs.get(st) or {}).get("rc"))))
        out.append((f"{st}: model loaded as FP8Linear", "FP8Linear" in str(c.get("base_layer_types")),
                    str(c.get("base_layer_types"))))
        uf = str((c.get("versions") or {}).get("unsloth_file") or "")
        out.append((f"{st}: on gfx1151", "gfx1151" in str(c.get("arch")), f"{c.get('arch')} {uf}"))
    return out


def base_shows_defect(base):
    c = _c(base)
    return bool(base.get("timed_out")) and c.get("stage") == "train" and not c.get("losses")


def head_is_fixed(head):
    c = _c(head)
    ls = c.get("losses") or []
    return (not head.get("timed_out") and c.get("stage") == "done" and bool(ls)
            and all(math.isfinite(x) for x in ls) and ls[-1] < ls[0])


def table(obs):
    rows = ["| state | rc | timed out | wall s | stage | losses | s/step | peak GB |", "|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        o = obs.get(st) or {}
        c = _c(o)
        rows.append(f"| {st} | {o.get('rc')} | {o.get('timed_out')} | {o.get('wall_s')} | {c.get('stage')} | "
                    f"{c.get('losses')} | {c.get('s_per_step')} | {c.get('peak_alloc_gb')} |")
    for st in ("base", "head"):
        rows.append(f"\n{st} log tail:\n```\n{str((obs.get(st) or {}).get('log_tail'))[-1200:]}\n```")
    return "\n".join(rows)
