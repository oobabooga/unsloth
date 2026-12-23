#!/usr/bin/env python3
"""Criteria for probes/vae_rows_probe.py: a 4-image decode peaks like one image, same pixels as one image at a time."""
from __future__ import annotations

TITLE = "4-image VAE decode on Strix Halo: one picture per call"
MODE = "differential"
NEEDS = ["rocm", "gpu", "integrated_gpu", "discrete_gpu", "linux", "windows"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for n, o in _states(obs).items():
        cells = o.get("cells") or {}
        errs = [f"{k}: {c['error']}" for k, c in cells.items() if c.get("error")]
        out.append((f"{n}: every cell measured", len(cells) == 6 and not errs, "; ".join(errs) or f"{len(cells)} cells"))
        out.append((f"{n}: gfx1151 on ROCm", bool(o.get("hip")) and "gfx1151" in str(o.get("arch")), f"{o.get('arch')} hip {o.get('hip')}"))
        out.append((f"{n}: Studio's VAE attention installed", len(o.get("attn_patched") or {}) == 3 and all(o["attn_patched"].values()), str(o.get("attn_patched"))))
        aa = {k: (c.get("aa_diff_255"), c.get("finite")) for k, c in cells.items()}
        out.append((f"{n}: the same picture decodes the same twice", bool(aa) and all(d is not None and d <= 1 and f for d, f in aa.values()), str(aa)))
    return out


def table(obs):
    rows = ["| state | cell | calls | peak MiB | one image MiB | seconds | runs | 4 solo s | equal solo | max diff /255 | A/A diff | OOM calls | OOM diff | check us |", "|" + "---|" * 14]
    for n, o in _states(obs).items():
        for k, c in (o.get("cells") or {}).items():
            g = c.get
            rows.append(f"| {n} | {k} | {g('calls')} | {g('peak_mib', 0):.0f} | {g('solo_peak_mib', 0):.0f} | {g('seconds', 0):.3f} | "
                        f"{[round(x, 3) for x in g('spread', [])]} | {g('solo_seconds', 0):.3f} | {g('equal_solo')} | {g('max_diff_255', -1):.3f} | {g('aa_diff_255', -1):.3f} | "
                        f"{g('oom_calls')} | {g('oom_diff_255')} | {g('row_chunk_us', -1):.1f} |")
        rows.append(f"| {n} | compiles | {o.get('compiles')} |" + " |" * 10)
    return "\n".join(rows)


def base_shows_defect(base):
    return all(c["calls"] == [4] and c["peak_mib"] > 1.8 * c["solo_peak_mib"] for c in base["cells"].values())


def head_is_fixed(head):
    return all(c["calls"] == [1] * 4 and c["max_diff_255"] <= max(c["aa_diff_255"], 0) + 1e-6 and c["peak_mib"] < 1.4 * c["solo_peak_mib"]
               and c.get("oom_diff_255", 0) <= c["aa_diff_255"] + 1e-6 for c in head["cells"].values())
