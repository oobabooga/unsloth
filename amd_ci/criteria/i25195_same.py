"""Criteria for probes/i25195_fix_probe.py on a torch that refuses a head of 512 itself, or Windows: nothing may change (#25195)."""
import importlib.util
from pathlib import Path

_s = importlib.util.spec_from_file_location("i25195_fix_criteria", Path(__file__).with_name("i25195_fix.py"))
_f = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_f)
TITLE = "gfx1151: same bits before and after"
MODE = "regression"
NEEDS, gates, table = _f.NEEDS, _f.gates, _f.table


def head_is_worse(base, head):
    diff, same, errs = [], 0, 0
    for n in ("core", "studio"):
        for b, h in zip(_f._t(base, n).get("rows") or [], _f._t(head, n).get("rows") or []):
            both = bool(b.get("error")) and bool(h.get("error"))  # e.g. torch.compile without MSVC on Windows
            ok = both or (b.get("sha") == h.get("sha") and b.get("ops") == h.get("ops") and b.get("sha"))
            errs += both
            same += bool(ok) and not both
            diff += [] if ok else [(n, b["d"], b["S"], b["mask"], b["gqa"], b["how"])]
    b, h = _f._t(base, "vae"), _f._t(head, "vae")
    for k in ("decode_compile_allowed", "latent_cache_salt"):
        diff += [] if b.get(k) == h.get(k) else [(k, b.get(k), h.get(k))]
    for n in ("studio_decode_bf16", "studio_decode_fp32", "trainer_encode_fp32"):
        ok = (b.get(n) or {}).get("sha") and b[n]["sha"] == (h.get(n) or {}).get("sha")
        same += bool(ok)
        diff += [] if ok else [n]
    return bool(diff), f"{same} results bit-identical, {errs} refused to run on both; different: {diff}"
