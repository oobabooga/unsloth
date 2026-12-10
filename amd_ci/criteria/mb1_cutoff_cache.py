"""Criteria: the compiled grouped GEMM gate no longer guards on the routed row count (one Dynamo frame across the
Triton row cutoff), and the second frame the pytest GPU check saw at the head came from a shared inductor cache.

base shows the defect: with the FX graph cache OFF and with a fresh, empty cache, the base compiles 2 frames across the
cutoff (its gate guards on M).
head is fixed: with the cache OFF and with a fresh, empty cache, exactly 1 frame; Triton engaged exactly at <= 64 rows;
compiled output and grads match eager.
cache_shared (one cache directory reused by both states, base first) is reported, not judged.
"""

MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia"]
JUDGED = ("cache_off", "cache_fresh")


def _cells(o):
    return (o or {}).get("cells") or {}


def gates(obs):
    out = []
    for st in [k for k in obs if not k.startswith("_")]:
        o = obs[st]
        cells = _cells(o)
        ck = str(o.get("checkout") or "<none>")
        for name in JUDGED:
            c = cells.get(name) or {}
            out.append((f"{st} {name} cell ran to the end", c.get("stage") == "done",
                        f"rc {c.get('rc')} stage {c.get('stage')} {str(c.get('error') or '')[:300]}"))
            out.append((f"{st} {name} imported its own unsloth_zoo", str(c.get("zoo_file") or "").startswith(ck),
                        str(c.get("zoo_file"))))
            out.append((f"{st} {name} ran on HIP gfx1151", bool(c.get("hip")) and "gfx1151" in str((c.get("device") or {}).get("arch")),
                        f"hip {c.get('hip')} {c.get('device')}"))
        fresh = cells.get("cache_fresh") or {}
        out.append((f"{st} cache_fresh started from an empty cache directory", fresh.get("cache_entries_before") == 0,
                    f"entries before {fresh.get('cache_entries_before')}"))
    return out


def _engagement_ok(c):
    seen = c.get("seen") or []
    return len(seen) == 6 and all(s["engaged"] == s["expect_engaged"] and s["close"] for s in seen)


def base_shows_defect(base):
    cells = _cells(base)
    frames = {n: (cells.get(n) or {}).get("frames") for n in JUDGED}
    ok = all(isinstance(f, int) and f >= 2 for f in frames.values())
    return ok, f"base frames {frames}; reasons {[(cells.get(n) or {}).get('guard_failures') for n in JUDGED]}"


def head_is_fixed(head):
    cells = _cells(head)
    frames = {n: (cells.get(n) or {}).get("frames") for n in JUDGED}
    eng = {n: _engagement_ok(cells.get(n) or {}) for n in JUDGED}
    ok = all(f == 1 for f in frames.values()) and all(eng.values())
    return ok, f"head frames {frames}; engagement and parity {eng}; reasons {[(cells.get(n) or {}).get('guard_failures') for n in JUDGED]}"


def state_is_fixed(name, obs):
    return head_is_fixed(obs)


def table(obs):
    rows = ["| state | config | frames | cache entries before | rows: engaged (expected) close | recompile reasons |",
            "|---|---|---|---|---|---|"]
    for st in [k for k in obs if not k.startswith("_")]:
        for name, c in _cells(obs[st]).items():
            seen = ", ".join(f"{s['rows']}: {s['engaged']} ({s['expect_engaged']}) {s['close']}" for s in c.get("seen") or [])
            rows.append(f"| {st} | {name} | {c.get('frames')} | {c.get('cache_entries_before')} | {seen} | "
                        f"{str(c.get('guard_failures') or c.get('error') or '')[:400]} |")
    return "\n".join(rows)
