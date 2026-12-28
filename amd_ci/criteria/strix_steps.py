"""Criteria (unsloth#27658): on gfx1151 Studio's launch turns the switches on, the words stay the same."""
from __future__ import annotations

import statistics

TITLE = "Strix Halo: Qwen4 and Qwen3.8-27B MTP step switches"
MODE = "differential"
NEEDS = ["rocm", "gpu", "integrated_gpu", "exclusive_gpu", "linux"]
STEP = {"GGML_HIP_STEP_FUSE", "LLAMA_RS_PENDING_FIRST", "GGML_CUDA_GET_ROWS_JOIN", "GGML_CUDA_INPUT_BATCH"}
WIDE = {"GGML_HIP_MMVQ_WIDE"}
MODELS = ("qwen4", "qwen38_27b")


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _runs(v):
    return [(m, r) for m, rs in (v.get("models") or {}).items() for r in rs]


def _shas(v, model):
    return {(c, s) for m, r in _runs(v) if m == model for c, x in r["cases"].items() for s in x["sha"]}


def _on(v, model, arm):
    return [set(r["switches"]) for m, r in _runs(v) if m == model and r["arm"] == arm]


def gates(obs):
    st = _states(obs)
    ok = [(n, m, r["arm"], bool(r["ready"] and r["alive_after"] and r["on_rocm"] and len(r["cases"]) == 4 and "long" in r))
          for n, v in st.items() for m, r in _runs(v)]
    drafts = all(sum(d[0] or 0 for c in r["cases"].values() for d in c["draft"]) > 0 for v in st.values() for _, r in _runs(v))
    return [("every server ran on the ROCm device and answered everything", len(ok) >= 16 and all(x[3] for x in ok), str([x for x in ok if not x[3]])),
            ("the MTP drafter ran", bool(ok) and drafts, "")]


def table(obs):
    rows = ["| state | model | arm | switches | tok/s per text (median) | long prompt tok/s | MiB used | words per text |", "|---|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        for m, r in _runs(v):
            tps = ", ".join(f"{c} {statistics.median(x['tps']):.2f}" for c, x in r["cases"].items())
            words = ", ".join("/".join(sorted(set(x["sha"]))) for x in r["cases"].values())
            rows.append(f"| {n} | {m} | {r['arm']} | {len(r['switches'])}: {' '.join(sorted(r['switches']))} | {tps} | {(r.get('long') or {}).get('pp')} | {r.get('used_mib')} | {words} |")
    for m in MODELS:
        words = set().union(*(_shas(v, m) for v in _states(obs).values()))
        rows += ["", f"{m}: same words in every state and arm: {len(words) == 4}"]
    return "\n".join(rows)


def base_shows_defect(base):
    return all(_on(base, m, "auto") and not any(s & (STEP | WIDE) for a in ("auto", "off") for s in _on(base, m, a)) for m in MODELS)


def head_is_fixed(head):
    want = {"qwen4": STEP, "qwen38_27b": WIDE}
    return all(
        _on(head, m, "auto")
        and all(s >= want[m] for s in _on(head, m, "auto"))
        and not any(s & (STEP | WIDE) for s in _on(head, m, "off"))
        and len(_shas(head, m)) == 4
        for m in MODELS
    )
