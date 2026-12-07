#!/usr/bin/env python3
"""Criteria AW11 (G913): unsloth + zoo main 2026-12-07 (432f3b76ac / d5de0aba51) vs main end of 2026-12-06 PT
(f939d97160 / f3b42a56dc) on gfx1151 Linux ROCm. Cells: ggufauto (tiny Qwen4-exp GGUF, gguf_packed + offload_layers=auto,
6 LoRA steps, then greedy decode use_cache True vs False), pyt (zoo GGUF kernel tests), moec / moenc (tiny Qwen3-MoE LoRA
12 steps, torch.compile on / off), qlora (Qwen3-0.6B 4-bit LoRA r16, 30 steps). Base cells run twice (A/A).
"""
from __future__ import annotations

TITLE = "AW12 G919: gfx1151 Windows health, main 2026-12-07 (416a78708c / zoo ec67e8f26b, incl. zoo #3445 #3447 #3448 #3449 #3450, unsloth #22069 #22103 #22110) vs 2026-12-06 main (f939d97160 / zoo f3b42a56dc): Qwen3-0.6B QLoRA 30 steps, GGUF packed offload auto + cached decode, MoE compile on/off; base twice (A/A)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu", "discrete_gpu", "exclusive_gpu", "windows"]
CELLS = ("ggufauto", "moec", "moenc", "qlora")
LOSS_CELLS = ("ggufauto", "qlora", "moec", "moenc")
IMPROVEMENTS = []


def _arms(o):
    return (o or {}).get("arms") or {}


def gates(obs):
    out = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        env = ((o.get("env") or {}).get("env") or {})
        out.append((f"{st}: environment on gfx1151 HIP torch",
                    "gfx1151" in str(env.get("arch")) and bool(env.get("hip")) and not (o.get("env") or {}).get("error"),
                    str({k: env.get(k) for k in ("torch", "hip", "arch", "transformers", "trl", "peft", "bitsandbytes")})[:300]
                    + " " + str((o.get("env") or {}).get("error") or "")[:300]))
        out.append((f"{st}: model download", o.get("download_rc") == 0, str(o.get("download_tail"))[-200:]))
        a = _arms(o).get(st) or {}
        out.append((f"{st}: arm checked out at the pinned SHAs",
                    bool(a) and a.get("unsloth_git_head") == a.get("unsloth_sha") and a.get("zoo_git_head") == a.get("zoo_sha"),
                    f"u {a.get('unsloth_git_head')} z {a.get('zoo_git_head')} {a.get('error') or ''}"))
        pu = str((a.get("paths") or {}).get("unsloth", "?")).replace("\\", "/")
        pz = str((a.get("paths") or {}).get("zoo", "?")).replace("\\", "/")
        for c, r in (a.get("cells") or {}).items():
            v = r.get("versions") or {}
            if v:
                uf = str(v.get("unsloth_file") or "").replace("\\", "/")
                zf = str(v.get("zoo_file") or "").replace("\\", "/")
                out.append((f"{st}/{c}: imported this arm's checkouts", uf.startswith(pu) and zf.startswith(pz),
                            f"{uf} | {zf}"))
        out.append((f"{st}: at least one cell ran", bool(a.get("cells")), str(list((a.get("cells") or {}).keys()))))
    return out


def _ok(r):
    return (r or {}).get("stage") == "done" and r.get("finite") is not False


def _pair(arm, c):
    cs = arm.get("cells") or {}
    return [x for x in (cs.get(c), cs.get(c + "@aa")) if x]


def _aa_loss(arm, c):
    p = _pair(arm, c)
    if len(p) < 2:
        return None
    la, lb = p[0].get("losses") or [], p[1].get("losses") or []
    if not la or len(la) != len(lb):
        return None
    return max(abs(x - y) for x, y in zip(la, lb))


def _rel_spread(vals):
    vals = [v for v in vals if isinstance(v, (int, float)) and v > 0]
    if len(vals) < 2:
        return 0.0
    return (max(vals) - min(vals)) / min(vals)


def findings(b, h):
    IMPROVEMENTS.clear()
    f = []
    g = (h.get("cells") or {}).get("ggufauto")
    if g is not None:
        if not _ok(g):
            f.append(f"ggufauto: head offload_layers='auto' run stopped at {g.get('stage')} ({str(g.get('error'))[:300]})")
        else:
            for k in ("swap_after_load", "swap_after_train"):
                n = (g.get(k) or {}).get("swapped_blocks")
                if n != 0:
                    f.append(f"ggufauto: head {k} swapped_blocks = {n} (Auto must swap 0 layers when the model fits)")
    if g is not None and _ok(g):
        gc = g.get("gen_check") or {}
        if gc.get("error"):
            f.append(f"ggufauto: head cached-generation check raised {gc['error'][:300]}")
        elif gc.get("match") is False and all(((x.get("gen_check") or {}).get("match") is True) for x in _pair(b, "ggufauto")):
            f.append(f"ggufauto: head decode use_cache=True {gc.get('tokens_cache')} != use_cache=False {gc.get('tokens_nocache')} "
                     f"(first mismatch {gc.get('first_mismatch')}, min top-2 margin {gc.get('min_top2_margin')})")
    hc = h.get("cells") or {}
    if _ok(hc.get("moec")) and _ok(hc.get("moenc")):
        la, lb = hc["moec"].get("losses") or [], hc["moenc"].get("losses") or []
        if la and lb:
            aa = _aa_loss(b, "moec")
            tol = max(5 * aa, 0.02) if aa is not None else 0.05
            d = abs(la[-1] - lb[-1])
            if d > tol:
                f.append(f"moe: head compile-on final loss {la[-1]:.4f} vs compile-off {lb[-1]:.4f} (|d| {d:.4f} > {tol:.4f})")
        bm = [x.get("graph_break_count") for x in _pair(b, "moec")]
        hm = hc["moec"].get("graph_break_count")
        if all(isinstance(v, int) for v in bm) and bm and isinstance(hm, int) and hm > max(bm):
            f.append(f"moec: {hm} graph breaks at head vs base {bm}")
    for c in CELLS:
        bp, hr = _pair(b, c), (h.get("cells") or {}).get(c)
        if not bp:
            continue
        if hr is None:
            f.append(f"{c}: not run at head")
            continue
        if any(_ok(x) for x in bp) and not _ok(hr):
            f.append(f"{c}: head stopped at {hr.get('stage')} ({str(hr.get('error'))[:300]}); base reached done")
            continue
        if not _ok(hr) or not all(_ok(x) for x in bp):
            continue
        if c == "pyt":
            bt = bp[0].get("tests") or {}
            for spec, hrec in (hr.get("tests") or {}).items():
                brec = bt.get(spec) or {}
                if hrec.get("absent"):
                    continue
                bbad = set((brec.get("failed") or []) + (brec.get("errors") or []))
                hbad = (hrec.get("failed") or []) + (hrec.get("errors") or [])
                new = [t for t in hbad if t not in bbad]
                if new:
                    f.append(f"pyt {spec}: new failures at head {new[:6]}")
                if hrec.get("crashed") and not brec.get("crashed"):
                    f.append(f"pyt {spec}: head pytest process crashed (rc {hrec.get('rc')}), base did not")
            continue
        if c in LOSS_CELLS and hr.get("losses") and bp[0].get("losses"):
            aa = _aa_loss(b, c)
            tol = max(5 * aa, 0.02) if aa is not None else 0.05
            d = abs(bp[0]["losses"][-1] - hr["losses"][-1])
            if d > tol:
                f.append(f"{c}: final loss {hr['losses'][-1]:.4f} vs base {bp[0]['losses'][-1]:.4f} (|d| {d:.4f} > {tol:.4f})")
        if c == "q4x":
            bc = max((x.get("census") or {}).get("block_compile_failed", 0) for x in bp)
            hc = (hr.get("census") or {}).get("block_compile_failed", 0)
            if hc > bc:
                f.append(f"q4x: 'block compile failed' lines {hc} at head vs {bc} at base")
        if c == "gen4":
            bv = [x.get("gen_tok_s") for x in bp]
            tol = max(0.10, 3 * _rel_spread(bv))
            if all(isinstance(v, (int, float)) for v in bv) and isinstance(hr.get("gen_tok_s"), (int, float)):
                if hr["gen_tok_s"] < min(bv) * (1 - tol):
                    f.append(f"gen4: {hr['gen_tok_s']} tok/s vs base {bv} (tol {tol:.0%})")
        else:
            bv = [x.get("s_per_step") for x in bp]
            tol = max(0.10, 3 * _rel_spread(bv))
            if all(isinstance(v, (int, float)) for v in bv) and isinstance(hr.get("s_per_step"), (int, float)):
                if hr["s_per_step"] > max(bv) * (1 + tol):
                    f.append(f"{c}: {hr['s_per_step']} s/step vs base {bv} (tol {tol:.0%})")
        if c.startswith("moecold"):
            bv = [x.get("first_step_s") for x in bp]
            hv = hr.get("first_step_s")
            if all(isinstance(v, (int, float)) for v in bv) and isinstance(hv, (int, float)):
                tol = max(0.15, 3 * _rel_spread(bv))
                if hv > max(bv) * (1 + tol):
                    f.append(f"{c}: cold first step {hv:.2f} s vs base {bv} (tol {tol:.0%})")
                elif hv < min(bv) * (1 - tol):
                    IMPROVEMENTS.append(f"{c}: cold first step {hv:.2f} s vs base {[round(v, 2) for v in bv]} ({(1 - hv / min(bv)):.0%} faster)")
        bm = [x.get("peak_alloc_gb") for x in bp]
        if all(isinstance(v, (int, float)) for v in bm) and isinstance(hr.get("peak_alloc_gb"), (int, float)):
            if hr["peak_alloc_gb"] > max(bm) * 1.05 + 0.1:
                f.append(f"{c}: peak alloc {hr['peak_alloc_gb']} GB vs base {bm}")
    return f


def _f(x, nd = 4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def table(obs):
    arms = {}
    for st in ("base", "head"):
        arms.update(_arms(obs.get(st)))
    rows = [f"- arm `{n}`: unsloth {a.get('unsloth_git_head')} zoo {a.get('zoo_git_head')} {a.get('error') or ''}"
            for n, a in arms.items()]
    env = (((obs.get("head") or {}).get("env") or {}).get("env") or {})
    rows += [f"- env: {env}", "",
             "| arm | cell | stage | s/step | loss first -> last | final loss | last grad norm | peak alloc / reserved GB | tok/s | bc failed / not bc / recompiles / graph breaks / tracebacks | optimizer | trainable |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, a in arms.items():
        for c, r in (a.get("cells") or {}).items():
            k = r.get("census") or {}
            ls = r.get("losses") or []
            rows.append(f"| {n} | {c} | {r.get('stage')} | {_f(r.get('s_per_step'))} | {_f(r.get('loss_first'))} -> {_f(r.get('loss_last'))} | "
                        f"{_f(ls[-1]) if ls else '-'} | {_f((r.get('grad_norms') or [None])[-1])} | {r.get('peak_alloc_gb')} / {r.get('peak_reserved_gb')} | {r.get('gen_tok_s', '-')} | "
                        f"{k.get('block_compile_failed')} / {k.get('not_block_compiled')} / {k.get('recompiles')} / {k.get('graph_breaks')} / {k.get('tracebacks')} | "
                        f"{r.get('optimizer_class', '-')} | {r.get('trainable', '-')} |")
    rows.append("")
    for n, a in arms.items():
        for c, r in (a.get("cells") or {}).items():
            for spec, t in (r.get("tests") or {}).items():
                rows.append(f"- {n} {c} {spec}: " + ("absent" if t.get("absent") else
                            f"rc {t.get('rc')} passed {len(t.get('passed') or [])} failed {t.get('failed')} errors {t.get('errors')} skipped {len(t.get('skipped') or {})} crashed {t.get('crashed', False)}"))
                for tid, m in list((t.get("fail_msgs") or {}).items())[:4]:
                    rows.append(f"  - {tid}: {m[:400]!r}")
    for n, a in arms.items():
        for c, r in (a.get("cells") or {}).items():
            k = r.get("census") or {}
            if k.get("block_compile_failed_lines"):
                rows.append(f"- {n} {c} block compile failed: {k['block_compile_failed_lines'][:3]}")
            if k.get("fallback_lines"):
                rows.append(f"- {n} {c} fallback lines: {k['fallback_lines'][:5]}")
            if c.startswith("moecold"):
                rows.append(f"- {n} {c} first step {r.get('first_step_s')} s, steps {r.get('step_s')}, backend {r.get('moe_backend')}, load {r.get('load_s')} s, "
                            f"autotune log {r.get('autotune_log')}, cache files {r.get('autotune_cache_files_before')} -> {r.get('autotune_cache_files_after')}, expert LoRA {r.get('expert_lora')}")
                rows.append(f"  - {n} {c} autotune lines {[x[:120] for x in (r.get('autotune_lines') or [])[:12]]}")
            if c.startswith("moe"):
                rows.append(f"- {n} {c} expert LoRA params {r.get('expert_lora')} names {r.get('trainable_names')} moe lines {k.get('moe_lines')}")
            if c.startswith("dora"):
                rows.append(f"- {n} {c} DoRA magnitude vectors {r.get('n_dora_magnitude')}")
            if c.startswith("moe"):
                rows.append(f"- {n} {c} backend {r.get('moe_backend')} dynamo off {r.get('dynamo_disabled')} graph breaks {r.get('graph_break_count')} counters {str(r.get('dynamo_counters'))[:600]} final loss {(r.get('losses') or [None])[-1]}")
            if c == "ggufauto":
                rows.append(f"  - {n} {c} gen_check {str({k: v for k, v in (r.get('gen_check') or {}).items() if k != 'traceback'})[:600]} {str((r.get('gen_check') or {}).get('traceback') or '')[-800:]}")
                rows.append(f"- {n} {c} offload kwargs {r.get('offload_kwargs')} packed {r.get('packed')} swap load {r.get('swap_after_load')} swap train {r.get('swap_after_train')} load {r.get('load_s')} s")
                rows.append(f"  - {n} {c} offload log lines {k.get('offload_text')}")
            if c.startswith("gen4"):
                rows.append(f"- {n} {c} text {str(r.get('gen_text'))[:80]!r} deterministic {r.get('deterministic')} 4bit linears {r.get('n_4bit_linear')} bnb {r.get('bnb')}")
            if r.get("stage") != "done" or r.get("error"):
                rows.append(f"- {n} {c} ERROR at {r.get('stage')}: {str(r.get('error'))[:600]!r}")
                tb = str(r.get("traceback") or r.get("log_tail") or "")[-1500:]
                if tb:
                    rows.append("```\n" + tb + "\n```")
    rows += ["", "### G917 / G918 diagnostics"]
    for n, a in arms.items():
        for c, r in (a.get("cells") or {}).items():
            if not c.startswith("g9_"):
                continue
            summ = {k: r.get(k) for k in ("stage", "error", "model_dtype", "dtype")}
            for lab, cmp in (r.get("compare") or {}).items():
                summ[lab] = {k: (cmp.get(k) or {}).get("max") if isinstance(cmp.get(k), dict) else cmp.get(k)
                             for k in ("gap_cache_forced_vs_nocache", "gap_manual_cache_vs_nocache", "gap_full_vs_nocache",
                                       "first_mismatch", "margin_at_mismatch", "scale")}
            if r.get("gguf_vs_fp32_ref_full"):
                summ["gguf_vs_fp32_ref_max"] = r["gguf_vs_fp32_ref_full"].get("max")
            if "moe" in c:
                summ.update({k: r.get(k) for k in ("s_per_step", "graph_break_count", "moe_backend", "packed_stats",
                                                   "flash_varlen_shapes", "customop_installed")})
                summ["loss_last"] = (r.get("losses") or [None])[-1]
                summ["graph_breaks"] = {k[:160]: v for k, v in (r.get("graph_breaks") or {}).items()}
            rows.append(f"- {n} {c}: {str(summ)[:1800]}")
            if r.get("error"):
                rows.append("```\n" + str(r.get("traceback") or r.get("log_tail") or "")[-1500:] + "\n```")
    return "\n".join(rows)


def head_is_worse(base, head):
    b, h = _arms(base).get("base") or {}, _arms(head).get("head") or {}
    if not h.get("cells"):
        return True, "head arm ran no cell"
    f = findings(b, h)
    if f:
        return True, "FAIL: " + " | ".join(f)
    imp = (" Improvements: " + " | ".join(IMPROVEMENTS)) if IMPROVEMENTS else ""
    return False, "PASS: every cell completes as at the base, losses within A/A tolerance, no extra block-compile failures, s/step / peak / tok/s / cold first step within tolerance." + imp
