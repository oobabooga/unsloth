#!/usr/bin/env python3
"""Expert LoRA beside shared experts: plain PEFT refuses the base's adapter and gives the trained logits at the head."""
TITLE = "Unsloth expert LoRA in plain transformers + PEFT and back in Unsloth, trained on gfx1151"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia"]
TOL = 0.05  # relative to the LoRA's own effect on the logits, bf16
SHARED = ("glm4_moe-16bit", "glm4_moe-16bit-patterns", "qwen2_moe-16bit")
CONTROL = "qwen3_moe-16bit"
REQUIRED = SHARED + (CONTROL,)


def _ok(step):
    e = (step or {}).get("rel_err")
    return (step or {}).get("rc") == 0 and e is not None and e <= TOL and step.get("lora_effect", 0) > 0.05


def _problems(o):
    cells, out = o.get("cells") or {}, []
    for name in REQUIRED + (("glm4_moe-4bit",) if (cells.get("glm4_moe-4bit", {}).get("train") or {}).get("rc") == 0 else ()):
        for step in ("plain", "reload"):
            s = cells.get(name, {}).get(step)
            if not _ok(s):
                out.append(f"{name} {step}: rc={(s or {}).get('rc')} rel_err={(s or {}).get('rel_err')} {(s or {}).get('err', '')[-160:]}")
    return out


def gates(obs):
    out = []
    for n in ("base", "head"):
        o = obs.get(n) or {}
        out.append((f"{n}: ROCm torch on gfx1151", bool(o.get("hip")) and "gfx1151" in str(o.get("arch")), f"{o.get('torch')} {o.get('arch')}"))
        c = o.get("cells") or {}
        bad = [k for k in REQUIRED if (c.get(k, {}).get("train") or {}).get("rc") != 0]
        out.append((f"{n}: every 16-bit model trained and saved", not bad, ", ".join(bad) or "ok"))
        out.append((f"{n}: control without shared experts is exact in plain PEFT", _ok(c.get(CONTROL, {}).get("plain")), str(c.get(CONTROL, {}).get("plain"))[:200]))
        r = [k for k in REQUIRED if not _ok(c.get(k, {}).get("reload"))]
        if n == "base":
            out.append(("base: Unsloth reloads its own adapters", not r, ", ".join(r) or "ok"))
    return out


def table(obs):
    rows = ["| state | cell | train | plain PEFT | Unsloth reload |", "|---|---|---|---|---|"]
    def show(s):
        s = s or {}
        if s.get("rel_err") is not None: return f"rel err {s['rel_err']:.2e} (LoRA effect {s['lora_effect']:.2f})"
        return "size mismatch" if "size mismatch" in s.get("err", "") else (s.get("err") or "-").strip().splitlines()[-1][:120]
    for n, o in obs.items():
        if n.startswith("_"): continue
        rows.append(f"| {n} | torch {o.get('torch')}, transformers {o.get('transformers')}, peft {o.get('peft')}, bnb {o.get('bitsandbytes')} | | | |")
        for k, c in (o.get("cells") or {}).items():
            t = c.get("train") or {}
            rows.append(f"| {n} | {k} | {'ok' if t.get('rc') == 0 else show(t)} | {show(c.get('plain'))} | {show(c.get('reload'))} |")
    return "\n".join(rows)


def base_shows_defect(base):
    p = ((base.get("cells") or {}).get("glm4_moe-16bit") or {}).get("plain") or {}
    return p.get("rc") not in (0, None) and "size mismatch" in p.get("err", "")


def head_is_fixed(head):
    return not _problems(head)


def state_is_fixed(name, o):
    p = _problems(o)
    return (not p, "; ".join(p))
