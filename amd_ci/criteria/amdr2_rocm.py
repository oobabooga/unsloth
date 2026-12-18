#!/usr/bin/env python3
"""Criteria: unsloth (ed9234e5d1 -> a8f4e57acb) + unsloth-zoo (ab7d51728b -> a6d8372a38), main of 2026-12-16 vs
2026-12-18, on gfx1151. Regression mode.

Head is WORSE than base when any of:
  * a head cell fails where the base cell finished
  * per-step losses of a deterministic cell differ head vs base beyond RTOL (SFT 16/4-bit, packed, Muon, MoE, save)
  * muon_nostack (UNSLOTH_MUON_STACK_APPLY=0) differs from muon_a at head (the stack apply claims bit-identical)
  * block CUDA graphs engaged on ROCm at head (auto phase "on", graphs built, tree managers) in any cell
  * GRPO at head: non-finite loss / kl / reward
  * merged-logit diff grows, LoRA GGUF export breaks, greedy ids change
  * a test id fails at the head that passed (or did not exist) at the base
  * median step time (sft16 a/b/c pooled, muon a/b pooled) slower at head by more than max(2 x A/A spread, 5%)
    -- only on an exclusive Linux GPU (AMD_CI_SHARED_GPU unset); elsewhere a note
Gates: each cell imported its own state's unsloth and unsloth_zoo on HIP; base sft16_a finished; pytest collected.
"""

from __future__ import annotations

import os

TITLE = ("unsloth + unsloth-zoo main 2026-12-16 vs 2026-12-18 on gfx1151: LoRA / QLoRA SFT, packed SFT, Muon, "
         "MoE QLoRA, GRPO, block CUDA graph auto decision, merge + LoRA GGUF, tests")
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu"]
RTOL = 2e-2
SAME = ("t_sft16_a", "t_sft16_b", "t_sft16_c", "t_packed4_a", "t_packed4_b", "t_muon_a", "t_muon_b", "sft16_a", "sft16_b", "sft16_c", "sft4", "packed16", "packed4", "muon_a", "muon_b", "muon_nostack", "moe4",
        "save16", "save4")


def _cell(o, k):
    return ((o or {}).get("cells") or {}).get(k) or {}


def _done(c):
    return c.get("stage") == "done" and c.get("ok") is True and not c.get("error")


def _close(a, b, rtol = RTOL):
    if not a or not b or len(a) != len(b):
        return False
    return all(abs(x - y) <= rtol * max(1.0, abs(x)) for x, y in zip(a, b))


def _losses(c):
    l = c.get("losses")
    return l if isinstance(l, list) else None


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        zd = str(o.get("zoo_dir") or "<none>")
        cells = o.get("cells") or {}
        uf = {str(c.get("unsloth_file")) for c in cells.values() if c.get("unsloth_file")}
        zf = {str(c.get("unsloth_zoo_file")) for c in cells.values() if c.get("unsloth_zoo_file")}
        out.append((f"{name} cells imported the state's unsloth", bool(uf) and all(f.startswith(ck) for f in uf),
                    ", ".join(sorted(uf)) or "no cells"))
        out.append((f"{name} cells imported the state's unsloth_zoo", bool(zf) and all(f.startswith(zd) for f in zf),
                    ", ".join(sorted(zf)) or "no cells"))
        out.append((f"{name} zoo at the expected commit",
                    o.get("zoo_head") == o.get("zoo_expected") and bool(o.get("zoo_head")),
                    f"{o.get('zoo_head')} vs {o.get('zoo_expected')}"))
        hips = {str((c.get("versions") or {}).get("hip")) for c in cells.values() if c.get("versions")}
        out.append((f"{name} cells ran on HIP", bool(hips) and "None" not in hips, f"hip {hips}"))
        n = sum((o.get(k) or {}).get("n_passed", 0) + (o.get(k) or {}).get("n_failed", 0)
                for k in ("pytest_core", "pytest_zoo"))
        ran = any(k in o for k in ("pytest_core", "pytest_zoo"))
        out.append((f"{name} pytest collected (or not requested)", n > 0 or not ran, f"{n} tests"))
    first = next(iter((obs.get("base") or {}).get("cells") or {}), "sft16_a")
    c = _cell(obs.get("base"), first)
    out.append((f"base {first} finished", _done(c), str(c.get("error") or c.get("stage"))[:400]))
    return out


def _med(xs):
    xs = sorted(xs or [])
    return xs[len(xs) // 2] if xs else None


def _pooled(cells, names, skip = 2):
    return _med([t for n in names for t in ((cells.get(n) or {}).get("step_times") or [])[skip:]])


def _per_cell(cells, names, skip = 2):
    return [m for m in (_med(((cells.get(n) or {}).get("step_times") or [])[skip:]) for n in names) if m]


def graphs_engaged(c):
    g = c.get("block_graphs") or {}
    auto = g.get("auto") or {}
    return bool(auto.get("phase") == "on" or (g.get("built") or 0) > 0 or (g.get("managers") or 0) > 0)


def timing(base, head):
    """(problems, notes) for the pooled step-time medians against the A/A spread across repeat cells."""
    problems, notes = [], []
    bc, hc = (base or {}).get("cells") or {}, (head or {}).get("cells") or {}
    exclusive = os.environ.get("AMD_CI_SHARED_GPU", "") in ("", "0")
    for group in (("sft16_a", "sft16_b", "sft16_c"), ("muon_a", "muon_b"), ("t_sft16_a", "t_sft16_b", "t_sft16_c"),
                  ("t_packed4_a", "t_packed4_b"), ("t_muon_a", "t_muon_b")):
        if not any(n in bc or n in hc for n in group):
            continue
        b, h = _pooled(bc, group), _pooled(hc, group)
        spread = []
        for cells in (bc, hc):
            m = _per_cell(cells, group)
            if len(m) >= 2:
                spread.append((max(m) - min(m)) / min(m))
        noise = max(spread) if spread else None
        if not (b and h):
            notes.append(f"timing {group[0][:-2]}: missing (base {b}, head {h})")
            continue
        ratio = h / b
        bar = max(2 * (noise or 0), 0.05)
        msg = (f"timing {group[0][:-2]}: base {b * 1e3:.2f} ms, head {h * 1e3:.2f} ms, head/base {ratio:.3f}, "
               f"A/A spread {noise if noise is None else round(noise, 3)}, bar {bar:.3f}")
        if ratio > 1 + bar and exclusive:
            problems.append(msg + " SLOWER")
        else:
            notes.append(msg + ("" if exclusive else " (shared GPU: not evidence)"))
    return problems, notes


def head_is_worse(base, head):
    problems, notes = [], []
    bc, hc = (base or {}).get("cells") or {}, (head or {}).get("cells") or {}
    for k in sorted(set(bc) | set(hc)):
        b, h = bc.get(k) or {}, hc.get(k) or {}
        if graphs_engaged(h):
            problems.append(f"{k}: block CUDA graphs engaged at head on ROCm: {h.get('block_graphs')}"[:600])
        if _done(b) and not _done(h):
            problems.append(f"{k}: head failed where base finished: {str(h.get('error'))[:300]}")
            continue
        if not _done(b) and _done(h):
            notes.append(f"{k}: base failed, head finished (base: {str(b.get('error'))[:200]})")
            continue
        if not (_done(b) and _done(h)):
            notes.append(f"{k}: failed on both (base: {str(b.get('error'))[:160]}; head: {str(h.get('error'))[:160]})")
            continue
        if k in SAME and not _close(_losses(b), _losses(h)):
            problems.append(f"{k}: losses differ base {_losses(b)} head {_losses(h)}")
        if k.startswith("grpo"):
            if not h.get("all_finite"):
                problems.append(f"{k}: non-finite loss / kl / reward at head")
            if not _close(_losses(b), _losses(h), 0.1):
                notes.append(f"{k}: GRPO losses differ (sampled, informational) base {_losses(b)} head {_losses(h)}")
        if k in ("save16", "save4"):
            if (h.get("merged_max_abs_logit_diff") or 0) > max(0.05, 2 * (b.get("merged_max_abs_logit_diff") or 0)):
                problems.append(f"{k}: merged logits diff head {h.get('merged_max_abs_logit_diff')} base "
                                f"{b.get('merged_max_abs_logit_diff')}")
            if b.get("lora_gguf_tensors") and not h.get("lora_gguf_tensors"):
                problems.append(f"{k}: LoRA GGUF export broke at head: {h.get('lora_gguf_error')}")
            elif b.get("lora_gguf_tensors") != h.get("lora_gguf_tensors"):
                notes.append(f"{k}: LoRA GGUF tensors base {b.get('lora_gguf_tensors')} head {h.get('lora_gguf_tensors')}")
        if k == "infer" and b.get("generated_ids") != h.get("generated_ids"):
            problems.append("infer: generated ids differ")
    a, n = hc.get("muon_a") or {}, hc.get("muon_nostack") or {}
    if _done(a) and _done(n) and _losses(a) != _losses(n):
        problems.append(f"muon stack apply vs per-weight (head): losses not identical {_losses(a)} vs {_losses(n)}")
    p, q = timing(base, head)
    problems += p
    notes += q
    for tag in ("pytest_core", "pytest_zoo"):
        bp, hp = (base or {}).get(tag) or {}, (head or {}).get(tag) or {}
        bfail = set(bp.get("failed") or [])
        new = sorted(set(hp.get("failed") or []) - bfail)
        if new:
            problems.append(f"{tag}: new failures at head: {new}")
        notes.append(f"{tag}: base {bp.get('n_passed')}p/{bp.get('n_failed')}f/{bp.get('n_skipped')}s, head "
                     f"{hp.get('n_passed')}p/{hp.get('n_failed')}f/{hp.get('n_skipped')}s; fixed at head: "
                     f"{sorted(bfail & set(hp.get('passed') or []))}")
    return bool(problems), "; ".join(problems + notes)[:8000]


def _fmt_med(xs):
    m = _med((xs or [])[2:])
    return round(m * 1e3, 2) if m else None


def table(obs):
    rows = ["| state | cell | stage | losses (first, last) | median step ms (after 2) | peak MiB | graphs | extra |",
            "|" + "---|" * 8]
    for name in ("base", "head"):
        for k, c in ((obs.get(name) or {}).get("cells") or {}).items():
            l = _losses(c)
            g = c.get("block_graphs") or {}
            gs = (f"mode={g.get('mode')} phase={(g.get('auto') or {}).get('phase')} why={(g.get('auto') or {}).get('why')} "
                  f"plat={g.get('platform_reason')} built={g.get('built')} mgr={g.get('managers')}") if g else "n/a"
            extra = []
            for key in ("optimizer_class", "args_optim", "padding_free", "kl", "reward", "all_finite",
                        "merged_max_abs_logit_diff", "lora_gguf_tensors", "vllm_diag", "trainer_class", "lora_gguf_error", "generated_ids",
                        "n_linear4bit", "moe_classes"):
                if c.get(key) is not None:
                    extra.append(f"{key}={str(c.get(key))[:160]}")
            err = (" ERR " + str(c.get("error"))[:200]) if c.get("error") else ""
            rows.append(f"| {name} | {k} | {c.get('stage')}{err} | {(l[0], l[-1]) if l else ''} | "
                        f"{_fmt_med(c.get('step_times'))} | "
                        f"{round(c['peak_alloc_mib'], 1) if c.get('peak_alloc_mib') else ''} | {gs} | "
                        f"{'; '.join(extra)} |")
    rows.append("")
    p, q = timing(obs.get("base"), obs.get("head"))
    rows += [f"- {x}" for x in p + q]
    rows.append("")
    for name in ("base", "head"):
        v = next((c.get("versions") for c in ((obs.get(name) or {}).get("cells") or {}).values() if c.get("versions")), {})
        rows.append(f"{name} versions: {v}")
    rows += ["", "| state | suite | passed | failed | skipped | failing tests |", "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for tag in ("pytest_core", "pytest_zoo"):
            p = (obs.get(name) or {}).get(tag) or {}
            rows.append(f"| {name} | {tag} | {p.get('n_passed')} | {p.get('n_failed')} | {p.get('n_skipped')} | "
                        f"{', '.join(p.get('failed') or []) or 'none'} |")
    rows.append("")
    for name in ("base", "head"):
        for tag in ("pytest_core", "pytest_zoo"):
            for t, m in sorted(((obs.get(name) or {}).get(tag) or {}).get("fail_msgs", {}).items()):
                rows.append(f"{name} FAIL `{t}`: {m[:400]!r}")
    return "\n".join(rows)
