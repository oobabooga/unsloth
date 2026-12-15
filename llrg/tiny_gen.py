#!/usr/bin/env python3
"""Trimmed builders/tiny_models.py for a runner that cannot reach the private HF dataset: generate the tiny
random-weight GGUFs the Tier 1 plan names (<name>-<quant>.gguf) with the BASE arm's grafted test-llama-archs,
quantize them with the base release's llama-quantize / llama-imatrix (same QUANTS args as tiny_models.py),
skip the cross-bundle verification and the MoE flag matrix (Tier 1 itself runs those on the GPU).

  python3 tiny_gen.py --graft GRAFT_DIR --release BASE_BUNDLE_DIR --want models.json --out DIR

Stdlib only; CPU only (the prep job masks every GPU).
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiny_models as T  # noqa: E402  (verbatim copy of builders/tiny_models.py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graft", required=True)
    ap.add_argument("--release", required=True, help="base bundle dir with llama-quantize / llama-imatrix")
    ap.add_argument("--want", required=True, help="JSON list of [name, quant]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    t0 = time.time()
    want = [tuple(x) for x in json.load(open(a.want, encoding="utf-8"))]
    archs = sorted({n.split("-")[0] for n, _ in want})
    out = os.path.abspath(a.out)
    for d in ("f32", "imatrix", "logs"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    regex = "^(" + "|".join(re.escape(x) for x in archs) + ")$"
    rc, _ = T.run([os.path.join(a.graft, "test-llama-archs"), "-o", os.path.join(out, "f32"), "-a", regex, "-s", str(a.seed)],
                  os.path.join(out, "logs", "generate.log"))
    if rc != 0:
        sys.exit(f"test-llama-archs -o failed rc={rc}: {open(os.path.join(out, 'logs', 'generate.log'), errors='replace').read()[-1500:]}")
    text = os.path.join(out, "imatrix", "calib.txt")
    T.gen_text(text)
    qargs = dict(T.QUANTS)
    man = {"want": want, "archs": archs, "models": {}}
    for name, quant in want:
        src = os.path.join(out, "f32", f"{name}.gguf")
        dst = os.path.join(out, f"{name}-{quant}.gguf")
        if not os.path.isfile(src):
            man["models"][f"{name}-{quant}"] = {"error": "not generated"}
            continue
        extra = []
        if quant == "IQ3_XXS":
            imat = os.path.join(out, "imatrix", f"{name}.imatrix.gguf")
            if not os.path.isfile(imat):
                T.run([os.path.join(a.release, "llama-imatrix"), "-m", src, "-f", text, "-o", imat, "-c", "128", "--chunks", "16",
                       "-ngl", "0", "--device", "none", "-t", "4"], os.path.join(out, "logs", f"imatrix_{name}.log"))
            if os.path.isfile(imat):
                extra = ["--imatrix", imat]
        q = qargs[quant]
        rc, _ = T.run([os.path.join(a.release, "llama-quantize")] + extra + q[:-1] + [src, dst, q[-1], "4"],
                      os.path.join(out, "logs", f"quantize_{name}-{quant}.log"))
        ok = rc == 0 and os.path.isfile(dst)
        man["models"][f"{name}-{quant}"] = {"rc": rc, "sha256": T.sha256_file(dst) if ok else None,
                                           "bytes": os.path.getsize(dst) if ok else 0}
        T.log(f"{name}-{quant}: rc={rc}")
    man["secs"] = round(time.time() - t0, 1)
    json.dump(man, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), indent=1)
    bad = [k for k, v in man["models"].items() if not v.get("sha256")]
    T.log(f"{len(want) - len(bad)}/{len(want)} models in {man['secs']}s; missing {bad}")
    return 0 if len(bad) < len(want) else 1


if __name__ == "__main__":
    sys.exit(main())
