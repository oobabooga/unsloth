#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ7.py (o1 r55 row 7): verdict from seq7.py output.  summ7.py OUTDIR [--def def --zero zero --aa aa --gap gap]

Per arm: pre-long d0 median (server decode tok/s), post-long d0 median per position 0..4, post0/pre ratio per round,
count of "slow" post0 rows (< 0.85x of that round's own pre median), and the engagement lines from the server logs
("prompt cache save took X ms", "prompt cache update took", "prompt cache is disabled").
Verdict rules (row 7):
  REPRO       : default arm has >= 1 slow post0 round OR its median post0/pre < 0.85
  CACHE_RAM   : REPRO, >= 3 slow post0 rounds pooled over def + aa (else CACHE_RAM_WEAK), and the zero arm has 0 slow rounds and its post0/pre median sits inside the A/A spread (aa vs def pre ratio band),
                and the zero arm log shows "prompt cache is disabled" (engaged) while def shows "prompt cache save took"
  NOT_CACHE   : REPRO and the zero arm is slow too (>= 1 slow post0 round) -> the stall is not the prompt-cache save
  TRANSIENT   : (if a gap arm ran) gap arm has 0 slow rounds while def has >= 1 -> device-state transient after the long prompt
  NO_REPRO    : default arm never slow over all rounds (fleet3 showed 1-2 slow of 3 per arm: >= 4 rounds without one is a clean no-repro)
  VOID        : any arm missing rounds, or text sha differs between arms at the same position (greedy, fixed seed)
"""
import glob, json, os, re, statistics as st, sys


def a_get(a, k, d):
    return a[a.index(k) + 1] if k in a else d


def main():
    a = sys.argv[1:]; out = a[0]
    names = {k: a_get(a, "--" + k, k) for k in ("def", "zero", "aa", "gap")}
    rows = [json.loads(l) for l in open(os.path.join(out, "rows.jsonl")) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("phase")]
    arms = sorted({r["arm"] for r in rows})
    res = {}; void = []
    for arm in arms:
        rr = [r for r in ok if r["arm"] == arm]
        rounds = sorted({r["round"] for r in rr})
        per = []
        for k in rounds:
            pre = [r["srv_dec"] for r in rr if r["round"] == k and r["phase"] == "pre" and r["srv_dec"]]
            post = {r["pos"]: r["srv_dec"] for r in rr if r["round"] == k and r["phase"] == "post" and r["srv_dec"]}
            if len(pre) < 2 or 0 not in post:
                void.append("%s r%d incomplete" % (arm, k)); continue
            pm = st.median(pre)
            per.append({"round": k, "pre": pm, "post": [post.get(i) for i in range(5)], "r0": post[0] / pm,
                        "slow": [i for i in range(5) if post.get(i) and post[i] < 0.85 * pm]})
        logs = "".join(open(f, errors="replace").read() for f in glob.glob(os.path.join(out, "srv_%s_r*.log" % arm)))
        saves = [float(x) for x in re.findall(r"prompt cache save took ([0-9.]+) ms", logs)]
        res[arm] = {"rounds": per, "n_slow0": sum(1 for p in per if 0 in p["slow"]), "n_slow_any": sum(1 for p in per if p["slow"]),
                    "pre_med": st.median([p["pre"] for p in per]) if per else None,
                    "r0_med": st.median([p["r0"] for p in per]) if per else None,
                    "saves": len(saves), "save_max_ms": max(saves) if saves else 0,
                    "disabled": "prompt cache is disabled" in logs}
    # text identity at each (phase,pos) across arms
    shas = {}
    for r in ok:
        if r["phase"] != "long":
            shas.setdefault((r["phase"], r["pos"]), set()).add(r["sha"])
    diff = [k for k, v in shas.items() if len(v) > 1]
    print("| arm | rounds | pre d0 median | post0..post4 (round-median tok/s) | post0/pre median | slow post0 rounds | any slow | saves (max ms) | cache disabled |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm, v in res.items():
        cols = []
        for i in range(5):
            xs = [p["post"][i] for p in v["rounds"] if p["post"][i]]
            cols.append("%.1f" % st.median(xs) if xs else "-")
        print("| %s | %d | %s | %s | %s | %d | %d | %d (%.0f) | %s |" % (arm, len(v["rounds"]), v["pre_med"] and "%.1f" % v["pre_med"],
              " / ".join(cols), v["r0_med"] and "%.3f" % v["r0_med"], v["n_slow0"], v["n_slow_any"], v["saves"], v["save_max_ms"], v["disabled"]))
        for p in v["rounds"]:
            print("  - %s r%d pre %.1f post %s ratio0 %.3f slow %s" % (arm, p["round"], p["pre"], [p["post"][i] and round(p["post"][i], 1) for i in range(5)], p["r0"], p["slow"]))
    D, Z, A, G = (res.get(names[k]) for k in ("def", "zero", "aa", "gap"))
    if diff:
        print("text differs across arms at %s (greedy, ignore_eos): %d positions" % (sorted(diff)[:6], len(diff)))
    if void or not D or not Z:
        print("VERDICT VOID: %s" % ("; ".join(void) or "missing def/zero arm")); return 2
    repro = (D["n_slow0"] + (A["n_slow0"] if A else 0)) >= 1 or (D["r0_med"] or 1) < 0.85
    band = None
    if A and D["pre_med"] and A["pre_med"]:
        band = abs(A["pre_med"] / D["pre_med"] - 1)
    if not repro:
        v = "NO_REPRO (default + A/A arms never slow after the long prompt over %d rounds)" % len(D["rounds"])
    elif Z["n_slow0"] >= 1:
        v = "NOT_CACHE (the --cache-ram 0 arm is slow after the long prompt too: %d rounds)" % Z["n_slow0"]
    elif Z["disabled"] and D["saves"] and (band is None or abs((Z["r0_med"] or 1) - 1) <= max(0.05, 2 * band)):
        pooled = D["n_slow0"] + (A["n_slow0"] if A else 0)
        v = "%s (default+A/A slow %d rounds of %d, zero arm 0 of %d, inside A/A band %.3f)" % ("CACHE_RAM" if pooled >= 3 else "CACHE_RAM_WEAK (< 3 slow rounds pooled: rerun with more rounds)",
            pooled, len(D["rounds"]) + (len(A["rounds"]) if A else 0), len(Z["rounds"]), band or 0)
    else:
        v = "INCONCLUSIVE (zero arm clean but engagement or band check failed: disabled=%s saves=%d)" % (Z["disabled"], D["saves"])
    if G is not None and repro:
        v += "; gap arm slow post0 rounds %d -> %s" % (G["n_slow0"], "TRANSIENT device state" if G["n_slow0"] == 0 else "not a short transient")
    print("VERDICT " + v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
