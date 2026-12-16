#!/usr/bin/env python3
"""Criteria: unsloth (2f0fff27a4 -> main 6775f055e3) + unsloth-zoo (da1f21eb1 -> main 10ab22744e) on gfx1151, base vs
head (AMR). Regression mode.

Head is WORSE than base when any of:
  * a head cell fails where the base cell finished
  * per-step losses of a training cell differ head vs base beyond RTOL; resume diffs; reload / generated ids
  * auto block CUDA graphs padded a batch to a length bucket on ROCm (auto must stay off there)
  * lora_init at head: the caller's RNG moved, or the two processes drew different LoRA A
  * a test id fails at the head that passed (or did not exist) at the base
Step time, peak memory and Dynamo graph breaks / recompiles are tabled and flagged as notes when head moves past the
A/A spread; judged by hand (timing on the exclusive group only).
Gates: each cell imported its own state's unsloth and unsloth_zoo on HIP; base sft16 finished; pytest collected.
"""

from __future__ import annotations

TITLE = "AMR unsloth + unsloth-zoo merges since 2f0fff27a4 / da1f21eb1 on gfx1151: LoRA / QLoRA SFT (tiny, Qwen3-0.6B, Llama-3.2-1B, packing on/off), label smoothing, DoRA, CUDA graph buckets, AdamW4bit, Muon, MoE GC, GRPO, LoRA init, VRAM budget, tests"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu"]
RTOL = 2e-2
GDN_RTOL = 5e-2
SAME = ("sft16", "sft16_rep", "sft4", "sft16_pack", "sft4_pack", "q06_16", "q06_16_rep", "q06_16_pack", "q06_4",
        "l1b_16", "l1b_4", "lsmooth16", "lsmooth16_pack", "dora16_odd", "cg_forced", "sft16_adamw4", "fullft_muon",
        "fullft_muon8", "moe_gc", "flm16", "flm4")
TIMED = ("sft16", "sft16_rep", "sft4", "sft16_pack", "sft4_pack", "q06_16", "q06_16_rep", "q06_16_pack", "q06_4",
         "l1b_16", "l1b_4", "lsmooth16", "dora16_odd", "moe_gc")
SUITES = ("pytest_core", "pytest_core_gloo", "pytest_studio", "pytest_zoo")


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
        if k in ("resume8", "resume_adamw4", "dpo"):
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
        if k in TIMED:
            bt, ht = _med((b.get("step_times") or [])[2:]), _med((h.get("step_times") or [])[2:])
            if bt and ht and ht > 1.15 * bt:
                notes.append(f"{k}: median step {bt} -> {ht} s (judge vs the A/A spread)")
            bm, hm = b.get("peak_alloc_mib"), h.get("peak_alloc_mib")
            if bm and hm and hm > 1.05 * bm + 16:
                notes.append(f"{k}: peak alloc {bm:.1f} -> {hm:.1f} MiB")
        bd, hd = (b.get("dynamo") or {}), (h.get("dynamo") or {})
        for q in ("graph_breaks", "recompiles", "unique_graphs"):
            if (hd.get(q) or 0) > (bd.get(q) or 0):
                notes.append(f"{k}: Dynamo {q} {bd.get(q)} -> {hd.get(q)} (head reasons {hd.get('graph_break_reasons')})")
        if k != "cg_forced":
            bs = (h.get("block_compile") or {}).get("BUCKET_STATS")
            bs = bs if isinstance(bs, dict) else {}
            if str(bs.get("padded", "0")) not in ("0", ""):
                problems.append(f"{k}: auto block CUDA graphs padded batches to buckets on ROCm: {bs}")
    li, lr = hc.get("lora_init") or {}, hc.get("lora_init_rep") or {}
    if _done(li) and _done(lr):
        if not (li.get("torch_rng_untouched") and li.get("cuda_rng_untouched") and li.get("python_rng_untouched")):
            problems.append(f"lora_init (head): caller RNG moved torch {li.get('torch_rng_untouched')} cuda "
                            f"{li.get('cuda_rng_untouched')} python {li.get('python_rng_untouched')}")
        if li.get("lora_A_digest") != lr.get("lora_A_digest"):
            problems.append(f"lora_init (head): LoRA A differs across processes {li.get('lora_A_digest')} vs "
                            f"{lr.get('lora_A_digest')}")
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
                        "rewards", "completion_len", "kl", "model_class", "dynamo", "dora_misaligned_layers", "dora_has_pad_mm_route", "n_dora_layers",
                        "label_smoothing_factor", "packing", "lora_A_digest", "torch_rng_untouched",
                        "cuda_rng_untouched", "python_rng_untouched", "has_capped_cuda_free_bytes", "budgets",
                        "train_s"):
                if c.get(key) is not None:
                    extra.append(f"{key}={str(c.get(key))[:160]}")
            bc_ = c.get("block_compile") or {}
            if bc_:
                extra.append("block=" + str({x: bc_.get(x) for x in ("_CUDAGRAPH_STATE", "BUCKET_STATS",
                                                                     "_auto_platform_reason", "wrapped_classes")})[:400])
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
