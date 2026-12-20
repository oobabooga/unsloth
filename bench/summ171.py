#!/usr/bin/env python3
"""summ171.py OUT_DIR [--kld-mean X --kld-p999 X --same-top-p X --gain-vk X --gain-hip X]: re-run ab171's analysis on a downloaded
artifact (out/ab171_raw.json), optionally with other thresholds; writes ab171_resumm.json / .md beside it and prints the report."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab171 as A  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--kld-mean", type=float, default=A.THR["kld_mean"]); ap.add_argument("--kld-p999", type=float, default=A.THR["kld_p999"])
ap.add_argument("--same-top-p", type=float, default=A.THR["same_top_p"])
ap.add_argument("--gain-vk", type=float, default=A.THR["min_gain_pct"]["vk"]); ap.add_argument("--gain-hip", type=float, default=A.THR["min_gain_pct"]["hip"])
a = ap.parse_args()
A.THR.update({"kld_mean": a.kld_mean, "kld_p999": a.kld_p999, "same_top_p": a.same_top_p, "min_gain_pct": {"vk": a.gain_vk, "hip": a.gain_hip}})
res = json.load(open(os.path.join(a.out, "ab171_raw.json"), encoding="utf-8"))
an = A.analyse(res, A.THR)
json.dump(an, open(os.path.join(a.out, "ab171_resumm.json"), "w", encoding="utf-8"), indent=1)
L = A.report(res, an, a.out, "ab171_resumm.md")
print("\n".join(L))
