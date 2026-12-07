#!/usr/bin/env python3
"""Criteria AW10 t2: unsloth #22035 head (15413a3285) vs its merge base (2eb79483c8), zoo e53abdeada both, gfx1151
Windows, Studio venv (whichever bitsandbytes Studio's install.ps1 installs; recorded). Cell dec = Qwen3-4B bnb 4-bit +
LoRA r16, for_inference, greedy decode 64 tokens at batch 1 / 16 / 64, arms ship and shipb (same shipped rule, A/A),
median of 3 timed reps. Regression mode. Head is WORSE when
  - dec reaches done at the base but not at the head,
  - at any batch, the head's ship decode time exceeds the base's by more than max(10%, 3 x the larger A/A spread),
  - at any batch, the head's tokens differ from its own A/A run (tok_match_vs_16 < 1 for shipb).
"""
from __future__ import annotations

TITLE = "AW10 t2: #22035 (gfx1151 bnb fused 4-bit rows 384) head vs merge base, Qwen3-4B QLoRA decode B1/16/64, gfx1151 Windows, Studio bnb"
MODE = "regression"
NEEDS = ["rocm", "gpu", "windows", "windows_rocm_wddm", "nvidia", "multi_gpu", "discrete_gpu", "exclusive_gpu"]
IMPROVEMENTS = []


def _arms(o):
    return (o or {}).get("arms") or {}


def _dec(o, name):
    return ((_arms(o).get(name) or {}).get("cells") or {}).get("dec") or {}


def gates(obs):
    out = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        env = ((o.get("env") or {}).get("env") or {})
        out.append((f"{st}: environment on gfx1151 HIP torch",
                    "gfx1151" in str(env.get("arch")) and bool(env.get("hip")) and not (o.get("env") or {}).get("error"),
                    str({k: env.get(k) for k in ("torch", "hip", "arch", "transformers", "bitsandbytes")})[:300]))
        a = _arms(o).get(st) or {}
        out.append((f"{st}: arm checked out at the pinned SHAs",
                    bool(a) and a.get("unsloth_git_head") == a.get("unsloth_sha") and a.get("zoo_git_head") == a.get("zoo_sha"),
                    f"u {a.get('unsloth_git_head')} z {a.get('zoo_git_head')} {a.get('error') or ''}"))
        d = _dec(o, st)
        v = d.get("versions") or {}
        pu = str((a.get("paths") or {}).get("unsloth", "?")).replace("\\", "/")
        uf = str(v.get("unsloth_file") or "").replace("\\", "/")
        out.append((f"{st}/dec: imported this arm's unsloth", bool(uf) and uf.startswith(pu), f"{uf} vs {pu}"))
        out.append((f"{st}/dec: ran", bool(d), str(d.get("stage"))))
    return out


def _rows(d):
    return {r["B"]: r for r in ((d.get("e2e") or {}).get("gen") or [])}


def head_is_worse(base, head):
    b, h = _dec(base, "base"), _dec(head, "head")
    if not h:
        return True, "head ran no dec cell"
    f = []
    if b.get("stage") == "done" and h.get("stage") != "done":
        f.append(f"dec: head stopped at {h.get('stage')} ({str(h.get('error'))[:300]})")
    br, hr = _rows(b), _rows(h)
    notes = []
    for B, x in hr.items():
        y = br.get(B)
        if not y:
            continue
        aa = max(abs(r["s"]["shipb"] - r["s"]["ship"]) / r["s"]["ship"] for r in (x, y))
        tol = max(0.10, 3 * aa)
        ratio = y["s"]["ship"] / x["s"]["ship"]
        notes.append(f"B{B}: base {y['s']['ship']:.2f} s -> head {x['s']['ship']:.2f} s ({ratio:.2f}x, A/A {aa:.1%})")
        if x["s"]["ship"] > y["s"]["ship"] * (1 + tol):
            f.append(f"dec B{B}: head {x['s']['ship']:.2f} s vs base {y['s']['ship']:.2f} s (tol {tol:.0%})")
        if (x.get("tok_match_vs_16") or {}).get("shipb", 1.0) < 1.0:
            f.append(f"dec B{B}: head tokens differ between its A/A runs")
    if f:
        return True, "FAIL: " + " | ".join(f) + " || " + " | ".join(notes)
    return False, "PASS: " + " | ".join(notes)


def table(obs):
    rows = []
    for st in ("base", "head"):
        a = _arms(obs.get(st)).get(st) or {}
        d = _dec(obs.get(st), st)
        v = d.get("versions") or {}
        rows.append(f"- {st}: unsloth {a.get('unsloth_git_head')} zoo {a.get('zoo_git_head')} bnb {v.get('bitsandbytes')} ({v.get('bnb_dist')}) "
                    f"rule {d.get('shipped_rule')} other_rule {v.get('other_rule')} max_rows {v.get('max_rows')} custom_fn {v.get('bnb_has_use_custom_fn')} stage {d.get('stage')}")
        if d.get("error"):
            rows.append(f"  - ERROR {str(d.get('error'))[:600]!r}\n```\n{str(d.get('traceback'))[-1500:]}\n```")
        if not d:
            rows.append(f"  - log {str(((a.get('cells') or {}).get('dec') or {}).get('log_tail'))[-1500:]!r}")
    rows += ["", "| arm | B | s ship | s shipb | prefill s | tok/s ship | engaged ship | tok match shipb |", "|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for B, r in _rows(_dec(obs.get(st), st)).items():
            rows.append(f"| {st} | {B} | {r['s'].get('ship'):.3f} | {r['s'].get('shipb'):.3f} | {r['prefill_s'].get('ship'):.3f} | "
                        f"{r['tok_per_s'].get('ship'):.1f} | {(r.get('engaged') or {}).get('ship')} | {(r.get('tok_match_vs_16') or {}).get('shipb')} |")
    return "\n".join(rows)
