"""Before the probe: the same one-line import order fix on both checkouts, then each side a second time in mirrored order (base, head, head2, base2). usage: sides.py STATES_JSON"""
import json, sys
from pathlib import Path
F = "studio/backend/core/inference/diffusion_fp8_triton_gemm.py"
p = Path(sys.argv[1]); s = json.loads(p.read_text(encoding = "utf-8")); a, b = s["paths"]["base"], s["paths"]["head"]
for side in (a, b):
    f = Path(side) / F; t = f.read_bytes().decode("utf-8"); nl = "\r\n" if "\r\n" in t else "\n"
    old = f"try:{nl}    import triton{nl}"; new = f"try:{nl}    import torch  # noqa: F401{nl}    import triton{nl}"
    if new not in t:
        assert t.count(old) == 1, (side, t.count(old)); f.write_bytes(t.replace(old, new).encode("utf-8"))
has = [("def noisy_win" in (Path(x) / "studio/backend/core/inference/diffusion_race_timing.py").read_text(encoding = "utf-8")) for x in (a, b)]
assert has == [False, True], has
s["paths"] = {"base": a, "head": b, "head2": b, "base2": a}
for k in ("head", "base"):
    s["commits"][k + "2"] = s["commits"][k]
p.write_text(json.dumps(s, indent = 1), encoding = "utf-8")
print("SIDES", json.dumps(s["paths"]), "change present base/head", has, "torch first on both")
