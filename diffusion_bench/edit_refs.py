# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Reference-image staging for edit cells: the same input image bytes on every stack.

A cell with ``edit_refs`` (plan.card_to_cell sets it from the card's ``edit_refs`` block for a kind "edit" card) is an
edit benchmark. Per request row the references are generated deterministically from the row's seed (no download, no
model): a procedural landscape scene (sky gradient, sun, hills, a house, trees, clouds) drawn with PIL, saved as PNG at
a fixed zlib level. The same seed gives the same bytes in every process on the VM, so the Studio arm (base64 data URL
in ``init_image`` / ``reference_images`` with ``workflow: "edit"`` on /api/inference/images/generate) and the BlineUI
arm (multipart POST /upload/image into its input dir, then the template's LoadImage nodes) condition on identical
files. Every row has its own seed, so every timed render gets a NEW reference (card trap new_reference_per_render: a
reused reference hits Studio's reference-latent cache).

Spec (cell["edit_refs"]):
  count        references per request (1 = init_image only; k > 1 adds k - 1 reference_images / image_2..k)
  width/height reference size in pixels (default 1024 x 1024 = 1 MP: every stack's resize policy maps it to itself)
  generator    "scene-v1" (the only one)
  png_level    PNG zlib level of the reference files (default 1)
  policy       {stack: text}: how each stack resizes a reference before encoding (recorded, and the parity gate
               compares the effective conditioning size computed by ``effective_size``)

Per request the backend records ``edit_refs`` (request facts): the sha256 / size / bytes of every reference it sent,
the stack's resize policy and the resulting conditioning size, and the stack's own engagement evidence (Studio's
gallery item workflow / reference_image_count; BlineUI's input-dir file hash after upload and the LoadImage nodes).
"""

from __future__ import annotations

import hashlib
import io
import math
import random
import threading
from pathlib import Path
from typing import Optional

GENERATORS = ("scene-v1",)
DEFAULT_SPEC = {"count": 1, "width": 1024, "height": 1024, "generator": "scene-v1", "png_level": 1}
SEED_STRIDE = 104_729  # the k-th reference of a row: seed + k * stride (not run_cell SAME_SEED_STRIDE 7919)

# How each stack sizes a reference before it is encoded, per graph / family. Used for the parity gate's effective
# conditioning size; the texts are what the record shows.
POLICIES = {
    "flux3-klein-edit": {
        "blineui": ("ReferenceMultiLatent resolution 'resize' 1.0 MP (template): area-scale to 1 MP, multiple of 16",
                    "mp", 1.0, 16),
        "studio": ("Studio FLUX.3 edit 'Match Image 1' at 1 MP, snapped to 16", "mp", 1.0, 16),
    },
    "qwen-image-2.1-edit": {
        "blineui": ("TextEncodeQwenImage21 resolution 0 (template): each reference keeps its own size, rounded to 32",
                    "own", None, 32),
        "studio": ("Studio Qwen-Image-2.1 reference_resolution default 1024: area-scale to 1024^2, multiple of 32",
                   "mp", 1.0, 32),
    },
    "qwen-image-edit-2511": {
        "blineui": ("FluxKontextImageScale (template): nearest Kontext bucket by aspect (~1 MP)", "mp", 1.0, 16),
        "studio": ("Studio Qwen-Image-Edit-2511: area-scale to 1 MP, multiple of 16", "mp", 1.0, 16),
    },
}

_lock = threading.Lock()


def spec_of(cell: dict) -> Optional[dict]:
    s = cell.get("edit_refs")
    if not s:
        return None
    out = {**DEFAULT_SPEC, **(s if isinstance(s, dict) else {})}
    if out["generator"] not in GENERATORS:
        raise ValueError(f"edit_refs.generator {out['generator']!r} unknown (have {GENERATORS})")
    out["count"] = max(1, int(out["count"]))
    return out


def _round(v: float, m: int) -> int:
    return max(m, int(round(v / m)) * m)


def effective_size(policy_key: Optional[str], stack: str, w: int, h: int) -> Optional[list]:
    """[w, h] the stack encodes a w x h reference at, or None when the policy is unknown for that family / stack."""
    pol = (POLICIES.get(policy_key or "") or {}).get(stack)
    if not pol:
        return None
    _, mode, mp, mult = pol
    if mode == "own":
        return [_round(w, mult), _round(h, mult)]
    scale = math.sqrt(mp * 1024 * 1024 / float(w * h))
    return [_round(w * scale, mult), _round(h * scale, mult)]


def policy_text(policy_key: Optional[str], stack: str) -> Optional[str]:
    pol = (POLICIES.get(policy_key or "") or {}).get(stack)
    return pol[0] if pol else None


def draw_scene(seed: int, width: int, height: int):
    """A deterministic landscape (PIL only; no numpy, no fonts): the same seed gives the same pixels everywhere."""
    from PIL import Image, ImageDraw

    rng = random.Random(int(seed))
    img = Image.new("RGB", (width, height))
    d = ImageDraw.Draw(img)
    top = (rng.randint(20, 120), rng.randint(60, 160), rng.randint(150, 255))
    bot = (rng.randint(180, 255), rng.randint(150, 230), rng.randint(120, 220))
    for y in range(height):
        t = y / max(1, height - 1)
        d.line([(0, y), (width, y)], fill = tuple(int(a + (b - a) * t) for a, b in zip(top, bot)))
    sx, sy, sr = rng.randint(width // 8, width * 7 // 8), rng.randint(height // 10, height // 3), rng.randint(40, 110)
    d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill = (255, rng.randint(190, 240), rng.randint(60, 140)))
    for _ in range(rng.randint(2, 5)):  # clouds
        cx, cy = rng.randint(0, width), rng.randint(height // 12, height // 3)
        for _ in range(5):
            r = rng.randint(30, 70)
            ox, oy = rng.randint(-80, 80), rng.randint(-20, 20)
            d.ellipse([cx + ox - r, cy + oy - r, cx + ox + r, cy + oy + r], fill = (245, 245, 250))
    for layer in range(3):  # hills, back to front
        base = int(height * (0.55 + 0.12 * layer))
        g = (rng.randint(40, 90) + 20 * layer, rng.randint(110, 170) - 15 * layer, rng.randint(40, 90))
        pts = [(0, height)]
        amp, freq, ph = rng.randint(20, 70), rng.uniform(1.0, 3.0), rng.uniform(0, 6.28)
        for x in range(0, width + 16, 16):
            pts.append((x, base + int(amp * math.sin(ph + freq * x / width * 6.28))))
        pts.append((width, height))
        d.polygon(pts, fill = g)
    hx, hy = rng.randint(width // 6, width * 3 // 5), int(height * 0.62)
    hw, hh = rng.randint(width // 7, width // 4), rng.randint(height // 9, height // 6)
    wall = (rng.randint(170, 240), rng.randint(140, 220), rng.randint(110, 200))
    d.rectangle([hx, hy, hx + hw, hy + hh], fill = wall, outline = (60, 40, 30), width = 3)
    d.polygon([(hx - 12, hy), (hx + hw // 2, hy - hh * 2 // 3), (hx + hw + 12, hy)],
              fill = (rng.randint(120, 190), rng.randint(30, 70), rng.randint(20, 60)))
    dw = hw // 5
    d.rectangle([hx + hw // 2 - dw // 2, hy + hh // 2, hx + hw // 2 + dw // 2, hy + hh], fill = (90, 55, 30))
    for k in (0, 1):
        wx = hx + hw // 8 + k * (hw * 5 // 8)
        d.rectangle([wx, hy + hh // 5, wx + dw, hy + hh // 5 + dw], fill = (150, 200, 240), outline = (40, 40, 40))
    for _ in range(rng.randint(3, 7)):  # trees
        tx, ty = rng.randint(0, width), int(height * rng.uniform(0.62, 0.85))
        th = rng.randint(height // 14, height // 7)
        d.rectangle([tx - 6, ty - th // 3, tx + 6, ty + th // 2], fill = (95, 60, 35))
        r = th // 2
        d.ellipse([tx - r, ty - th, tx + r, ty - th // 3 + r // 2], fill = (30, rng.randint(90, 140), 45))
    return img


def png_bytes(img, level: int) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format = "PNG", compress_level = int(level), optimize = False)
    return buf.getvalue()


def refs_for(cell: dict, row: dict, cache_dir: Optional[Path] = None) -> list:
    """The references of one request row: [{index, seed, sha256, bytes, width, height, png_level, path, data}].
    ``data`` is the PNG bytes (not recorded); ``path`` a cached copy under cache_dir when given."""
    spec = spec_of(cell)
    if spec is None:
        return []
    out = []
    for k in range(spec["count"]):
        seed = int(row["seed"]) + k * SEED_STRIDE
        path = None
        data = None
        if cache_dir is not None:
            cache_dir = Path(cache_dir)
            path = cache_dir / f"ref_{spec['generator']}_{spec['width']}x{spec['height']}_l{spec['png_level']}_{seed}.png"
            with _lock:
                if path.exists():
                    data = path.read_bytes()
        if data is None:
            data = png_bytes(draw_scene(seed, int(spec["width"]), int(spec["height"])), spec["png_level"])
            if path is not None:
                with _lock:
                    cache_dir.mkdir(parents = True, exist_ok = True)
                    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
                    tmp.write_bytes(data)
                    tmp.replace(path)
        out.append({"index": k, "seed": seed, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                    "width": int(spec["width"]), "height": int(spec["height"]), "png_level": spec["png_level"],
                    "path": str(path) if path else None, "data": data})
    return out


def data_url(ref: dict) -> str:
    import base64

    return "data:image/png;base64," + base64.b64encode(ref["data"]).decode("ascii")


def facts(refs: list, stack: str, policy_key: Optional[str], **extra) -> dict:
    """The request fact a backend records: what it sent (never the bytes) + its policy and conditioning size."""
    return {"stack": stack, "count": len(refs), "policy_key": policy_key,
            "policy": policy_text(policy_key, stack),
            "refs": [{k: r[k] for k in ("index", "seed", "sha256", "bytes", "width", "height", "png_level")}
                     | {"effective": effective_size(policy_key, stack, r["width"], r["height"])} for r in refs],
            **extra}


def check_pair(fa: Optional[dict], fb: Optional[dict], la: str, lb: str) -> tuple:
    """(ok | None, detail) for the parity gate: same reference bytes (sha256), same sizes, same effective
    conditioning size under each stack's resize policy, and each side's engagement evidence."""
    if not fa or not fb:
        return None, f"edit reference facts missing ({la}: {bool(fa)}, {lb}: {bool(fb)})"
    bad = []
    ra, rb = fa.get("refs") or [], fb.get("refs") or []
    if len(ra) != len(rb):
        bad.append(f"reference count {la}={len(ra)} {lb}={len(rb)}")
    for x, y in zip(ra, rb):
        if x.get("sha256") != y.get("sha256"):
            bad.append(f"reference {x.get('index')} bytes differ ({la} {str(x.get('sha256'))[:12]} vs "
                       f"{lb} {str(y.get('sha256'))[:12]})")
        if (x.get("width"), x.get("height")) != (y.get("width"), y.get("height")):
            bad.append(f"reference {x.get('index')} size {la}={x.get('width')}x{x.get('height')} "
                       f"{lb}={y.get('width')}x{y.get('height')}")
        if x.get("effective") is None or y.get("effective") is None:
            bad.append(f"reference {x.get('index')} resize policy unknown ({la}: {x.get('effective')}, "
                       f"{lb}: {y.get('effective')})")
        elif list(x["effective"]) != list(y["effective"]):
            bad.append(f"reference {x.get('index')} conditioning size {la}={x['effective']} {lb}={y['effective']} "
                       f"({fa.get('policy')} | {fb.get('policy')})")
    for f, lab in ((fa, la), (fb, lb)):
        for p in engagement_problems(f):
            bad.append(f"{lab}: {p}")
    if bad:
        return False, "; ".join(bad)
    r0 = ra[0] if ra else {}
    return True, (f"{len(ra)} reference(s), same bytes {str(r0.get('sha256'))[:12]}, {r0.get('width')}x"
                  f"{r0.get('height')} -> {r0.get('effective')} on both")


def engagement_problems(f: dict) -> list:
    """What says the stack did NOT condition on the staged references."""
    out = []
    st = f.get("stack")
    if st == "studio":
        ev = f.get("studio") or {}
        if ev.get("workflow") != "edit":
            out.append(f"Studio gallery item workflow {ev.get('workflow')!r}, not 'edit'")
        want = max(0, int(f.get("count") or 0) - 1)
        got = ev.get("reference_image_count")
        if want and got is not None and int(got) != want:
            out.append(f"Studio reference_image_count {got}, sent {want}")
    elif st == "blineui":
        ev = f.get("blineui") or {}
        on_disk = ev.get("input_sha256") or []
        sent = [r.get("sha256") for r in f.get("refs") or []]
        if on_disk != sent:
            out.append(f"BlineUI input-dir files {[s[:12] if s else s for s in on_disk]} != uploaded "
                       f"{[s[:12] for s in sent]}")
        if int(ev.get("load_image_nodes") or 0) != len(sent):
            out.append(f"BlineUI graph has {ev.get('load_image_nodes')} LoadImage node(s) for {len(sent)} reference(s)")
    return out


def record_problems(rec: dict) -> list:
    """Timed-record rule: every request carries reference facts, engaged, and no two timed requests (new / conc)
    share a reference (trap new_reference_per_render)."""
    # the concurrent path's warm-up requests (warmup_c*) never copy request facts into the record (run_cell
    # _run_concurrent): only the kinds whose facts are recorded are required to carry them
    reqs = [r for r in rec.get("requests") or [] if r.get("kind") in ("new", "conc", "cold")
            or (r.get("kind") == "warmup" and not str(r.get("id") or "").startswith("warmup_c"))]
    probs, seen = [], {}
    for r in reqs:
        f = r.get("edit_refs")
        if not f:
            probs.append(f"edit request {r.get('id')} carries no edit_refs facts (references not staged)")
            continue
        for p in engagement_problems(f):
            probs.append(f"edit request {r.get('id')}: {p}")
        if r.get("kind") in ("new", "conc"):
            for x in f.get("refs") or []:
                if x.get("sha256") in seen:
                    probs.append(f"edit request {r.get('id')} reuses the reference of {seen[x['sha256']]}")
                seen.setdefault(x.get("sha256"), r.get("id"))
    return probs[:20]
