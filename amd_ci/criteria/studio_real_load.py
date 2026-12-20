#!/usr/bin/env python3
"""Criteria (DIAGNOSTIC): chat-only Studio on Windows gfx1151, real Qwen4-35B-A3B UD-Q4_K_XL Auto load per
state. Pairs with probes/studio_real_load_probe.py. Informational: records argv -c, the env Studio added
(GGML_HIP_HC_PROMPT_FUSE), health and one completion per state; the head is worse only when it fails
where the base succeeded or plans a context above 262144."""

from __future__ import annotations

TITLE = "Studio chat-only HIP: listed-arch HC fuse, real Qwen4 Auto load (Windows gfx1151)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["windows", "gpu", "integrated_gpu", "rocm"]
MAX_CTX = 262144


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _real(v):
    return next((s for s in ((v.get("load") or {}).get("spawns") or []) if not s.get("plan_only")), None)


def _flag(argv, *names):
    hit = None
    for i, t in enumerate(argv or []):
        if t in names and i + 1 < len(argv):
            hit = argv[i + 1]
    return hit


def _ctx(v):
    s = _real(v)
    c = _flag(s["argv"], "-c", "--ctx-size") if s else None
    try:
        return int(c)
    except (TypeError, ValueError):
        return None


def _ok(v):
    ld = v.get("load") or {}
    comp = ld.get("completion") or {}
    return bool((ld.get("health") or {}).get("status") == 200 and comp.get("status") == 200)


def gates(obs):
    out = []
    st = _states(obs)
    out.append(("every state's probe ran and the child wrote its load record",
                all(v.get("_probe_rc") == 0 and v.get("load") for v in st.values()),
                ", ".join(f"{n}: rc={v.get('_probe_rc')} load={'yes' if v.get('load') else 'no'} fatal={v.get('fatal')}"
                          for n, v in st.items())))
    own = []
    for n, v in st.items():
        f = ((v.get("load") or {}).get("module_files") or {}).get("llama_cpp") or ""
        ck = (v.get("checkout") or "").replace("/", "\\").lower()
        own.append((n, bool(ck) and f.replace("/", "\\").lower().startswith(ck), f))
    out.append(("each state ran its own studio/backend llama_cpp.py", bool(own) and all(o for _, o, _ in own),
                ", ".join(f"{n}: {f}" for n, _, f in own)))
    out.append(("a real llama-server spawn was recorded in every state", all(_real(v) for v in st.values()),
                ", ".join(f"{n}: {bool(_real(v))}" for n, v in st.items())))
    return out


def table(obs):
    rows = ["| state | torch | list-devices ROCm0 | listed arch | lib reads HC | -c | HC env | health | completion | load s |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        ld = v.get("load") or {}
        s = _real(v) or {}
        dev = [l.strip() for l in ((ld.get("list_devices_raw") or {}).get("stdout") or "").splitlines() if "ROCm" in l]
        comp = ld.get("completion") or {}
        rows.append(f"| {n} | {(ld.get('torch') or {}).get('importable')} | {'; '.join(dev)[:120] or '-'} | "
                    f"{ld.get('hip_listed_arch_of_listed', 'n/a')} | {ld.get('lib_reads_hc')} | {_ctx(v)} | "
                    f"{(s.get('env_added') or {}).get('GGML_HIP_HC_PROMPT_FUSE', '-')} | "
                    f"{(ld.get('health') or {}).get('status', (ld.get('health') or {}).get('error', '-'))} | "
                    f"{comp.get('status', comp.get('error', '-'))} {str(comp.get('content'))[:40]!r} | {ld.get('load_seconds')} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    hc, bc = _ctx(head), _ctx(base)
    if hc is not None and hc > MAX_CTX and (bc is None or hc > bc):
        return True, f"head planned -c {hc} > {MAX_CTX} and above base {bc}"
    if _ok(base) and not _ok(head):
        return True, "base reached health and answered; head did not"
    return False, f"base -c {bc} ok={_ok(base)}; head -c {hc} ok={_ok(head)}"
