"""Shared gates and table for criteria/vgn_correct.py and criteria/vgn_timing.py (probes/vgn_probe.py)."""
from __future__ import annotations

import statistics as st

_GN = ("rocm_gn_act", "rocm_gn")


def _ok(r):
    return bool(r) and not r.get("error") and r.get("rc") == 0 and not r.get("missing")


def _gn_calls(x):
    return sum((x.get("engaged_per_decode") or {}).get(k, 0) for k in _GN)


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    arch = (h.get("env") or {}).get("arch") or ""
    out = [("gfx1151", arch.startswith("gfx1151"), arch),
           ("head tree has the pass, base does not", bool(h.get("head_has_gn_pass")) and not h.get("base_has_gn_pass"),
            f"{h.get('head_has_gn_pass')} / {h.get('base_has_gn_pass')}")]
    for item in ((h.get("args") or {}).get("items") or "").split(","):
        r = h.get(item) or {}
        if item.startswith(("cdec_", "sdec_")):
            arms = r.get("arms") or []
            good = [x for x in arms if _ok(x)]
            heads = [x for x in good if x.get("tree") == "head" and x.get("arm") == "studio"]
            bases = [x for x in good if x.get("tree") == "base" and x.get("arm") == "studio"]
            out.append((f"{item} arms ok", bool(arms) and len(good) == len(arms), f"{len(good)}/{len(arms)}"))
            out.append((f"{item} head fused GN ran / base 0", bool(heads) and bool(bases)
                        and all(_gn_calls(x) > 0 for x in heads) and all(_gn_calls(x) == 0 for x in bases),
                        str([(x.get("tree"), x.get("engaged_per_decode")) for x in heads[:1] + bases[:1]])))
            out.append((f"{item} each arm imports its own tree", all(
                f"{x['tree']}/studio" in str(x.get("studio_file", "")).replace(chr(92), "/") for x in heads + bases),
                str([(x.get("tree"), x.get("studio_file")) for x in (heads + bases)[:2]])))
            out.append((f"{item} outputs finite", all(x.get("finite") for x in good), ""))
            if item.startswith("cdec_"):
                c = (r.get("cmp") or {}).get("head_vs_base") or {}
                # Studio's VAE gate for the fused passes: decode PSNR vs stock > 40 dB (bf16)
                out.append((f"{item} head vs base PSNR > 40 dB", (c.get("psnr") or 0) > 40, str(r.get("cmp"))))
        elif item.startswith("soft_"):
            out.append((f"{item} ran", _ok(r), str(r.get("error", ""))[-300:]))
        elif item in ("e2e_klein", "e2esmoke_klein"):
            arms = r.get("arms") or []
            good = [x for x in arms if _ok(x) and x.get("verdict") == "ok"]
            want = 6 if item == "e2e_klein" else 2
            out.append((f"{item} arms ok", len(arms) == want and len(good) == want, f"{len(good)}/{len(arms)}"))
            eng = lambda x: sum((x.get("engaged_total") or {}).get(k, 0) for k in _GN)  # noqa: E731
            out.append((f"{item} head engaged / base 0",
                        all(eng(x) > 0 for x in good if x["tree"] == "head")
                        and all(eng(x) == 0 for x in good if x["tree"] == "base") and bool(good),
                        str([(x["tree"], x.get("engaged_total")) for x in good[:2]])))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (base and head arms both run inside the head step)"


def _med(v):
    return st.median(v) if v else None


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')}", f"item seconds {h.get('item_s')}", ""]
    for item in ((h.get("args") or {}).get("items") or "").split(","):
        r = h.get(item) or {}
        L.append(f"## {item}")
        if item.startswith(("cdec_", "sdec_")):
            by: dict = {}
            for x in r.get("arms") or []:
                if x.get("error"):
                    L.append(f"{x.get('tree')} {x.get('tag')} ERROR {x['error'][-800:]}")
                if x.get("med_ms") is not None:
                    by.setdefault(f"{x.get('arm')}:{x.get('tree')}", []).append(x)
            for k, xs in by.items():
                v = [x["med_ms"] for x in xs]
                L.append(f"{k}: med {_med(v):.1f} ms rounds {[round(y, 1) for y in v]} spread {max(v) / min(v) - 1:.2%}"
                         f" peak_alloc {max(x.get('peak_alloc_gib', 0) for x in xs):.3f} GiB"
                         f" engaged {xs[0].get('engaged_per_decode')} steps {xs[0].get('studio_steps')}")
            b, hh = by.get("studio:base"), by.get("studio:head")
            if b and hh:
                mb, mh = _med([x["med_ms"] for x in b]), _med([x["med_ms"] for x in hh])
                L.append(f"decode base {mb:.1f} -> head {mh:.1f} ms ({(mh / mb - 1):+.2%}, {mb / mh:.3f}x)")
            if r.get("cmp"):
                L.append(f"cmp {r['cmp']}")
        elif item.startswith("soft_"):
            keys = ("half_math_calls_per_decode", "q_shape", "score_tile_shape", "chunks_per_call", "decode_med_ms",
                    "decode_ms", "decode_equal_plain_vs_safe", "softmax_bitwise_equal", "softmax_max_abs",
                    "attn_out_bitwise_equal", "softmax_tile_ms", "softmax_ms_per_decode",
                    "safe_softmax_share_of_decode", "saving_share_of_decode", "error")
            for k in keys:
                if k in r:
                    L.append(f"{k}: {r[k]}")
        elif item in ("e2e_klein", "e2esmoke_klein"):
            by: dict = {}
            for x in r.get("arms") or []:
                if x.get("verdict") != "ok":
                    L.append(f"{x.get('tree')} a{x.get('arm_index')} ERROR {str(x.get('error'))[-300:]}"
                             f" {str(x.get('traceback'))[-1500:]}")
                    continue
                by.setdefault(x["tree"], []).append(x)
                g = [y for y in x.get("gens") or [] if not y.get("warm")]
                L.append(f"{x['tree']} a{x['arm_index']}: s/img {[y['s_per_image'] for y in g]} med "
                         f"{x.get('med_s_per_image')} decode ms {[y['decode_ms'] for y in g]} peak_alloc "
                         f"{max((y['peak_alloc_gib'] for y in g), default=None)} GiB load {x.get('load_s')} s "
                         f"vae {x.get('vae_class')} fused_rocm {x.get('vae_fused_rocm_after')} "
                         f"engaged {x.get('engaged_total')} status {x.get('status')}")
            if by.get("base") and by.get("head"):
                sb = [x["med_s_per_image"] for x in by["base"]]
                sh = [x["med_s_per_image"] for x in by["head"]]
                db = [x["med_decode_ms"] for x in by["base"]]
                dh = [x["med_decode_ms"] for x in by["head"]]
                L.append(f"render s/img base {sb} head {sh}: med {_med(sb):.3f} -> {_med(sh):.3f} "
                         f"({_med(sh) / _med(sb) - 1:+.2%}); A/A spread base {max(sb) / min(sb) - 1:.2%} head "
                         f"{max(sh) / min(sh) - 1:.2%}")
                L.append(f"decode ms in render base {db} head {dh}: med {_med(db):.1f} -> {_med(dh):.1f} "
                         f"({_med(dh) / _med(db) - 1:+.2%}); decode share of render (base) "
                         f"{_med(db) / 1e3 / _med(sb):.2%}")
            L.append(f"image PSNR head vs base (first arm each, per seed) {r.get('img_psnr_head_vs_base')}")
        L.append("")
    return "\n".join(L)
