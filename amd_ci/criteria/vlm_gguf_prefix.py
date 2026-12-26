"""Criteria: the exported projector is named mmproj-*.gguf (LM Studio only pairs that)."""
TITLE = "Vision GGUF export after a GPU LoRA step: projector file name"
MODE = "differential"
NEEDS = ["gpu", "nvidia", "multi_gpu", "mlx"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _ran(v):
    return not v.get("error") and v.get("on_disk") and "cuda" in str(v.get("device")) and (v.get("grad_norm") or 0) > 0


def gates(obs):
    return [(f"{n}: trained on the GPU and exported", bool(_ran(v)), str(v.get("error") or v.get("device"))[-600:]) for n, v in _states(obs).items()]


def table(obs):
    rows = ["| state | device | loss | grad norm | files |", "|---|---|---|---|---|"]
    rows += [f"| {n} | {v.get('device')} | {v.get('loss')} | {v.get('grad_norm')} | {', '.join(v.get('files') or [])} |" for n, v in _states(obs).items()]
    return "\n".join(rows)


def _projectors(v):
    return [f for f in v.get("files") or [] if "mmproj" in f]


def base_shows_defect(base):
    p = _projectors(base)
    return len(p) == 1 and not p[0].startswith("mmproj-")


def head_is_fixed(head):
    p = _projectors(head)
    return len(p) == 1 and p[0].startswith("mmproj-") and len(head["files"]) == 3
