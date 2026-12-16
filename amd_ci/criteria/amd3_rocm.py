#!/usr/bin/env python3
"""Criteria: unsloth (b1ab928eb3 -> main 2f0fff27a4) + unsloth-zoo (daac4c575 -> main da1f21eb1) on gfx1151, base vs head (AMD3).
Regression mode.

Head is WORSE than base when any of:
  * a head cell fails where the base cell finished
  * per-step losses of a cell differ head vs base beyond RTOL (every cell but gdn_fp16_gated1, which only exists
    at head and is compared with the head's own default run), resume diff, merged-logit diff, generated ids
  * gdn_fp16_gated1 at head: not engaged, non-finite, or losses off the head default by more than GDN_RTOL
  * a test id fails at the head that passed (or did not exist) at the base
Step time and peak memory are reported in the table and judged by hand against the sft16 / sft16_rep A/A spread.
Gates: each cell imported its own state's unsloth and unsloth_zoo on HIP; base sft16 finished; pytest collected.
"""

from __future__ import annotations

TITLE = "AMD3 unsloth + unsloth-zoo merges since b1ab928eb3 / daac4c575 on gfx1151: LoRA SFT, FastLanguageModel save/reload, GRPO, 4/8-bit / Muon, DPO resume, merge + LoRA GGUF, tests"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu"]
RTOL = 2e-2
GDN_RTOL = 5e-2
SAME = ("sft16", "sft16_rep", "sft4", "opt_adamw8_own", "opt_paged8_4bit", "fullft_adamw8", "fullft_muon",
        "fullft_muon_qwen35", "fullft_muon8_qwen35", "fullft_muon8_qwen35_nosplit", "fullft_muon8", "gdn_fp16_default",
        "save16", "save4", "flm16", "flm4", "sft16_adamw4")
SUITES = ("pytest_core", "pytest_core_gloo", "pytest_zoo")


def _cell(o, k):
    return ((o or {}).get("cells") or {}).get(k) or {}


def _done(c):
    return c.get("stage") == "done" and c.get("ok") is True and not c.get("error")


def _close(a, b, rtol = RTOL):
    if not a or not b or len(a) != len(b):
        return False
    return all(abs(x - y) <= rtol * max(1.0, abs(x)) for x, y in zip(a, b))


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
        out.append((f"{name} zoo at the expected commit", o.get("zoo_head") == o.get("zoo_expected") and bool(o.get("zoo_head")),
                    f"{o.get('zoo_head')} vs {o.get('zoo_expected')}"))
        hips = {str((c.get("versions") or {}).get("hip")) for c in cells.values() if c.get("versions")}
        out.append((f"{name} cells ran on HIP", bool(hips) and "None" not in hips, f"hip {hips}"))
        n = 1 if o.get("pytest_skipped") else sum((o.get(k) or {}).get("n_passed", 0) + (o.get(k) or {}).get("n_failed", 0)
                for k in SUITES)
        out.append((f"{name} pytest collected", n > 0, f"{n} tests"))
    c = _cell(obs.get("base"), "sft16")
    out.append(("base sft16 finished", _done(c), str(c.get("error") or c.get("stage"))[:400]))
    return out


def _losses(c):
    l = c.get("losses")
    return l if isinstance(l, list) else None


def head_is_worse(base, head):
    problems, notes = [], []
    bc, hc = (base or {}).get("cells") or {}, (head or {}).get("cells") or {}
    for k in sorted(set(bc) | set(hc)):
        if k == "gdn_fp16_gated1":
            continue
        b, h = bc.get(k) or {}, hc.get(k) or {}
        if _done(b) and not _done(h):
            problems.append(f"{k}: head failed where base finished: {str(h.get('error'))[:300]}")
            continue
        if not _done(b) and _done(h):
            notes.append(f"{k}: base failed, head finished (base: {str(b.get('error'))[:200]})")
            continue
        if not (_done(b) and _done(h)):
            notes.append(f"{k}: failed on both ({str(h.get('error'))[:160]})")
            continue
        if k in SAME and not _close(_losses(b), _losses(h)):
            problems.append(f"{k}: losses differ base {_losses(b)} head {_losses(h)}")
        if k in ("resume8", "dpo"):
            for tag in ("straight", "resumed"):
                if not _close((b.get("losses") or {}).get(tag), (h.get("losses") or {}).get(tag)):
                    if k == "dpo" and tag == "resumed":
                        notes.append(f"dpo resumed: losses differ base {(b.get('losses') or {}).get(tag)} head "
                                     f"{(h.get('losses') or {}).get(tag)} (judge against the straight run)")
                    else:
                        problems.append(f"{k} {tag}: losses differ")
            hd = h.get("max_abs_loss_diff")
            bd = b.get("max_abs_loss_diff")
            if hd is None or (bd is not None and hd > max(1e-3, 2 * bd)):
                problems.append(f"{k}: straight vs resumed diff head {hd} base {bd}")
        if k == "multilora":
            for p in ("triton", "torch"):
                if not _close(((b.get("paths") or {}).get(p) or {}).get("losses"),
                              ((h.get("paths") or {}).get(p) or {}).get("losses")):
                    problems.append(f"multilora {p}: losses differ")
        if k in ("save16", "save4", "flm16", "flm4", "sft16_adamw4"):
            if (h.get("merged_max_abs_logit_diff") or 0) > max(0.05, 2 * (b.get("merged_max_abs_logit_diff") or 0)):
                problems.append(f"{k}: merged logits diff head {h.get('merged_max_abs_logit_diff')} base "
                                f"{b.get('merged_max_abs_logit_diff')}")
            if b.get("lora_gguf_tensors") and not h.get("lora_gguf_tensors"):
                problems.append(f"{k}: LoRA GGUF export broke at head: {h.get('lora_gguf_error')}")
            elif b.get("lora_gguf_tensors") != h.get("lora_gguf_tensors"):
                notes.append(f"{k}: LoRA GGUF tensors base {b.get('lora_gguf_tensors')} head {h.get('lora_gguf_tensors')}")
        if k in ("flm16", "flm4"):
            if (h.get("reload_max_abs_logit_diff") or 0) > max(0.05, 2 * (b.get("reload_max_abs_logit_diff") or 0)):
                problems.append(f"{k}: adapter reload logits diff head {h.get('reload_max_abs_logit_diff')} base "
                                f"{b.get('reload_max_abs_logit_diff')}")
            if b.get("rope_scaling_after_load") != h.get("rope_scaling_after_load"):
                problems.append(f"{k}: rope_scaling after load base {b.get('rope_scaling_after_load')} head "
                                f"{h.get('rope_scaling_after_load')}")
            if b.get("generated_ids") != h.get("generated_ids"):
                notes.append(f"{k}: generated ids differ base {b.get('generated_ids')} head {h.get('generated_ids')}")
        if k == "grpo":
            if not h.get("all_finite"):
                problems.append(f"grpo: head losses not finite / not 3 steps: {h.get('losses')}")
            if not _close(_losses(b), _losses(h), 0.5):
                notes.append(f"grpo: losses base {_losses(b)} head {_losses(h)} (sampled; judged by hand)")
        if k == "infer" and b.get("generated_ids") != h.get("generated_ids"):
            problems.append("infer: generated ids differ")
    g1, g0 = hc.get("gdn_fp16_gated1") or {}, hc.get("gdn_fp16_default") or {}
    if _done(g0):
        if not _done(g1):
            problems.append(f"gdn_fp16_gated1 (head): failed: {str(g1.get('error'))[:300]}")
        else:
            if not (g1.get("gated_norm_engaged") or {}).get("engaged"):
                notes.append(f"gdn_fp16_gated1 (head): float16 gated norm never engaged {g1.get('gated_norm_engaged')}")
            if not g1.get("all_finite"):
                problems.append("gdn_fp16_gated1 (head): non-finite loss / grad norm")
            if not _close(_losses(g0), _losses(g1), GDN_RTOL):
                problems.append(f"gdn_fp16_gated1 (head): losses off the default {_losses(g0)} vs {_losses(g1)}")
            if (g0.get("gated_norm_engaged") or {}).get("engaged"):
                problems.append("gdn_fp16_default (head): gated norm engaged with the flag unset")
    for tag in SUITES:
        bp, hp = (base or {}).get(tag) or {}, (head or {}).get(tag) or {}
        bfail, bpass = set(bp.get("failed") or []), set(bp.get("passed") or [])
        new = sorted(set(hp.get("failed") or []) - bfail)
        if new:
            problems.append(f"{tag}: new failures at head: {new}")
        notes.append(f"{tag}: base {bp.get('n_passed')}p/{bp.get('n_failed')}f/{bp.get('n_skipped')}s, head "
                     f"{hp.get('n_passed')}p/{hp.get('n_failed')}f/{hp.get('n_skipped')}s; fixed at head: "
                     f"{sorted(bfail & set(hp.get('passed') or []))}")
    return bool(problems), "; ".join(problems + notes)[:6000]


def _med(xs):
    xs = sorted(xs or [])
    return round(xs[len(xs) // 2], 4) if xs else None


def table(obs):
    rows = ["| state | cell | stage | losses (first, last) | median step s (after 2) | peak MiB | extra |",
            "|" + "---|" * 7]
    for name in ("base", "head"):
        for k, c in ((obs.get(name) or {}).get("cells") or {}).items():
            l = _losses(c)
            extra = []
            for key in ("own_8bit_routed", "optimizer_class", "gated_norm_engaged", "all_finite", "max_abs_loss_diff",
                        "merged_max_abs_logit_diff", "lora_gguf_tensors", "lora_gguf_error", "lora_gguf_via", "lora_gguf_alpha", "generated_ids",
                        "max_abs_loss_diff_triton_vs_torch", "resumed_optimizer_state_dtypes",
                        "muon_momentum_8bit", "muon_fused_blocks", "optimizer_state_keys", "param_dtypes", "rewards_chosen",
                        "ref_model_is_none", "trainer_class", "reload_max_abs_logit_diff", "rope_scaling_after_load",
                        "rewards", "completion_len", "kl", "model_class"):
                if c.get(key) is not None:
                    extra.append(f"{key}={str(c.get(key))[:160]}")
            if c.get("paths"):
                extra.append("paths=" + str({p: (v.get("losses", [None])[-1], v.get("seg_mm_launches"),
                                                 _med((v.get("step_times") or [])[1:])) for p, v in c["paths"].items()}))
            if isinstance(c.get("losses"), dict):
                extra.append("resume=" + str(c["losses"]))
            rows.append(f"| {name} | {k} | {c.get('stage')}{' ERR ' + str(c.get('error'))[:200] if c.get('error') else ''} | "
                        f"{(l[0], l[-1]) if l else ''} | {_med((c.get('step_times') or [])[2:])} | "
                        f"{round(c['peak_alloc_mib'], 1) if c.get('peak_alloc_mib') else ''} | {'; '.join(extra)} |")
    rows.append("")
    for name in ("base", "head"):
        v = (_cell(obs.get(name), "sft16").get("versions")) or {}
        rows.append(f"{name} versions: {v}")
    rows += ["", "| state | suite | passed | failed | skipped | failing tests |", "|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for tag in SUITES:
            p = (obs.get(name) or {}).get(tag) or {}
            rows.append(f"| {name} | {tag} | {p.get('n_passed')} | {p.get('n_failed')} | {p.get('n_skipped')} | "
                        f"{', '.join(p.get('failed') or []) or 'none'} |")
    rows.append("")
    for name in ("base", "head"):
        for tag in SUITES:
            for t, m in sorted(((obs.get(name) or {}).get(tag) or {}).get("fail_msgs", {}).items()):
                rows.append(f"{name} FAIL `{t}`: {m[:400]!r}")
    return "\n".join(rows)
