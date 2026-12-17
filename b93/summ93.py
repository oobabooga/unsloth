#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ93.py OUT: row 93 verdict from job93.sh outputs (stdlib only). Gates in order, the first FAIL / VOID decides:
  A/A probe   |probe_b/probe_a - 1| > 2%                                   -> BADHOST (caller re-runs the job once)
  gate test   test-depth-mix-norm-gate prints "OK"                         else FAIL
  ops         every arm x {DEPTH_MIX_FUSE, DEPTH_MIX}: rc 0, "n/n tests passed" with n > 0, no FAIL line   else FAIL
  engagement  B: 0 fused chains with pre/post > 0 and 0 nq-4 chains (stock AMD rule); N and NW: pre > 0 chains > 0 and the
              "depth mix norms fused on cc" line; W and NW: nq-4 chains > 0                                 else VOID (not engaged)
  shadow      info only (rounding-equal by design; differing-byte chains split pre-norm / post-norm / plain)
  KLD         B2 is the same-binary control; arm X PASS if mean KLD(X) <= max(1.5 x KLD(B2), 1e-4) and same-top-p(X) >= 99.5%
              (both ub1 and ub8)                                                                       else FAIL
  greedy      B2 token ids must equal B (else VOID: nondeterministic host); arm identical, or KLD PASS and first divergence
              >= 64 tokens in every prompt                                                             else FAIL
  speed       per round r: ratio(X) = tg(X)/tg(B); band = max_r |tg(B2)/tg(B) - 1|; band > 1% -> VOID cell;
              NW PASS if median ratio >= 1.02 and median - 1 > band + 0.5%; N, W reported (PASS if >= 1.005 and > band)
  studio      (STUDIO=1) qbench decode tok/s per scen, ratio NW/B per round (median), band from B_aa/B (> 1% = VOID cell);
              PASS if d0 and chat median ratio >= 1.02 beyond band and text sha NW == B for the greedy-free rows (info)
"""
import glob, json, os, re, statistics as st, sys

O = sys.argv[1]
L = []
verdict = None


def p(*a):
    L.append(" ".join(str(x) for x in a))


def rd(f):
    try:
        return open(f, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""


def tg(f):
    try:
        d = json.load(open(f))
        return float([r for r in d if r.get("n_gen", 0) > 0][0]["avg_ts"])
    except Exception:
        return None


def decide(v, why):
    global verdict
    if verdict is None and v in ("FAIL", "VOID", "BADHOST"):
        verdict = "%s (%s)" % (v, why)


p("# row 93 summary:", O)
# ---- A/A probe
a, b = tg(os.path.join(O, "bench", "probe_a.json")), tg(os.path.join(O, "bench", "probe_b.json"))
if a and b:
    d = abs(b / a - 1); p("A/A probe tg128 %.2f vs %.2f: %.2f%% %s" % (a, b, 100 * d, "BADHOST" if d > 0.02 else "ok"))
    if d > 0.02:
        decide("BADHOST", "A/A probe %.2f%%" % (100 * d))
else:
    p("A/A probe: missing"); decide("VOID", "no A/A probe")
if os.path.exists(os.path.join(O, "BADHOST")):
    decide("BADHOST", rd(os.path.join(O, "BADHOST")).strip())
# ---- gate test
g = rd(os.path.join(O, "ops", "gate.log"))
p("gate test:", "OK" if "OK" in g else "FAIL " + g[-200:])
if "OK" not in g:
    decide("FAIL", "gate test")
# ---- op tests
for arm in ("B", "N", "W", "NW"):
    for op in ("DEPTH_MIX_FUSE", "DEPTH_MIX"):
        t = rd(os.path.join(O, "ops", "%s_%s.log" % (arm, op)))
        m = re.findall(r"(\d+)/(\d+) tests passed", t)
        ok = "rc=0" in t and bool(m) and all(x == y and int(y) > 0 for x, y in m) and not re.search(r"\bFAIL\b", t)
        p("ops %-2s %-14s %s %s" % (arm, op, "OK" if ok else "FAIL", m[-1] if m else "no tests"))
        if not ok:
            decide("FAIL", "op test %s %s" % (arm, op))
# ---- engagement
E = {}
for arm in ("B", "N", "W", "NW"):
    t = rd(os.path.join(O, "eng", arm + ".log"))
    E[arm] = dict(fused=len(re.findall(r": fused ", t)), pre=len(re.findall(r"pre [12] post", t)),
                  post=len(re.findall(r"post [12]\s*$", t, re.M)), nq4=len(re.findall(r", nq 4,", t)),
                  info=t.count("depth mix norms fused on cc"))
    p("engagement %-2s %s" % (arm, E[arm]))
if E["B"]["pre"] or E["B"]["post"] or E["B"]["nq4"]:
    decide("VOID", "B arm already fuses norms / nq 4 (not the stock AMD rule)")
for arm in ("N", "NW"):
    if not (E[arm]["pre"] > 0 and E[arm]["info"] > 0):
        decide("VOID", "%s not engaged (pre %d, info %d)" % (arm, E[arm]["pre"], E[arm]["info"]))
for arm in ("W", "NW"):
    if E[arm]["nq4"] == 0:
        decide("VOID", "%s: no 4-query mix fused" % arm)
# ---- shadow (info)
for arm in ("N", "NW"):
    t = rd(os.path.join(O, "shadow", arm + ".log"))
    last = {}; cnt = {"pre": [0, 0], "post": [0, 0], "plain": [0, 0]}
    for line in t.splitlines():
        m = re.search(r"node (\d+) \(.*\): fused .* pre (\d) post (\d)", line)
        if m:
            last[m.group(1)] = (int(m.group(2)), int(m.group(3))); continue
        m = re.match(r"depth_mix_shadow: node (\d+) .*: (\d+)/(\d+) differ", line)
        if m:
            pr, po = last.get(m.group(1), (0, 0)); k = "post" if po else ("pre" if pr else "plain")
            cnt[k][0] += 1; cnt[k][1] += int(m.group(2)) > 0
    p("shadow %-2s chains checked / with differing bytes: %s" % (arm, {k: "%d/%d" % (v[0], v[1]) for k, v in cnt.items()}))
# ---- KLD
K = {}
for ub in (1, 8):
    for arm in ("B2", "N", "W", "NW"):
        t = rd(os.path.join(O, "kld", "%s_ub%d.log" % (arm, ub)))
        k = re.findall(r"Mean\s+KLD:\s+([-0-9.e+]+)", t); s = re.findall(r"Same top p:\s+([0-9.]+)", t)
        K[(arm, ub)] = (float(k[-1]) if k else None, float(s[-1]) if s else None)
    aa = K[("B2", ub)][0]
    p("KLD ub%d B2 (A/A) %s top %s" % (ub, aa, K[("B2", ub)][1]))
    for arm in ("N", "W", "NW"):
        k, s = K[(arm, ub)]
        ok = k is not None and s is not None and aa is not None and k <= max(1.5 * aa, 1e-4) and s >= 99.5
        p("KLD ub%d %-2s %s top %s %s" % (ub, arm, k, s, "PASS" if ok else "FAIL"))
        K[(arm, ub, "ok")] = ok
        if not ok:
            decide("FAIL", "KLD %s ub%d" % (arm, ub))
# ---- greedy
G = {}
for arm in ("B", "B2", "N", "W", "NW"):
    try:
        G[arm] = json.load(open(os.path.join(O, "greedy", arm + ".json")))
    except Exception:
        G[arm] = None


def first_div(x, y):
    for i, (u, v) in enumerate(zip(x, y)):
        if u != v:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


if not G["B"] or not G["B2"]:
    decide("VOID", "greedy B/B2 missing")
else:
    aa = [first_div(x["tokens"], y["tokens"]) for x, y in zip(G["B"], G["B2"])]
    p("greedy B2 vs B first divergence:", aa)
    if any(v is not None for v in aa):
        decide("VOID", "greedy B2 != B (nondeterministic)")
    for arm in ("N", "W", "NW"):
        if not G[arm]:
            decide("FAIL", "greedy %s missing" % arm); continue
        dv = [first_div(x["tokens"], y["tokens"]) for x, y in zip(G["B"], G[arm])]
        kok = all(K.get((arm, ub, "ok")) for ub in (1, 8))
        ok = all(v is None for v in dv) or (kok and all(v is None or v >= 64 for v in dv))
        p("greedy %-2s first divergence vs B %s (n tokens %s) %s" % (arm, dv, [len(x["tokens"]) for x in G[arm]], "PASS" if ok else "FAIL"))
        if not ok:
            decide("FAIL", "greedy %s" % arm)
# ---- speed
R = {}
for f in glob.glob(os.path.join(O, "bench", "r*_*.json")):
    m = re.match(r"r(\d+)_(\w+)\.json", os.path.basename(f))
    if m:
        R.setdefault(int(m.group(1)), {})[m.group(2)] = tg(f)
rounds = sorted(r for r in R if R[r].get("B") and R[r].get("B2"))
if not rounds:
    decide("VOID", "no complete bench round")
else:
    band = max(abs(R[r]["B2"] / R[r]["B"] - 1) for r in rounds)
    p("speed rounds %d, B tg128 %s, A/A band %.2f%%" % (len(rounds), [round(R[r]["B"], 2) for r in rounds], 100 * band))
    if band > 0.01:
        decide("VOID", "speed A/A band %.2f%% > 1%%" % (100 * band))
    for arm in ("N", "W", "NW"):
        rs = [R[r][arm] / R[r]["B"] for r in rounds if R[r].get(arm)]
        if not rs:
            continue
        med = st.median(rs)
        ok = (med >= 1.02 and med - 1 > band + 0.005) if arm == "NW" else (med >= 1.005 and med - 1 > band)
        p("speed %-2s tg128 ratio median %.4f (per round %s) %s" % (arm, med, [round(x, 4) for x in rs], "PASS" if ok else "no gain"))
        if arm == "NW" and not ok:
            decide("FAIL", "NW tg128 %.2f%% (needs >= +2%% beyond band)" % (100 * (med - 1)))
# ---- studio
rows = []
for line in rd(os.path.join(O, "studio", "rows.jsonl")).splitlines():
    try:
        rows.append(json.loads(line))
    except Exception:
        pass
if rows:
    D = {}
    for r in rows:
        if r.get("status") == "ok" and r.get("dec"):
            D.setdefault((r["scen"], r["round"]), {}).setdefault(r["arm"], []).append(r["dec"])
    for scen in ("d0", "d16k", "chat"):
        ks = [k for k in D if k[0] == scen and all(a in D[k] for a in ("B", "NW", "B_aa"))]
        if not ks:
            p("studio %s: incomplete" % scen); continue
        mean = lambda v: sum(v) / len(v)
        rat = [mean(D[k]["NW"]) / mean(D[k]["B"]) for k in ks]; aa = [abs(mean(D[k]["B_aa"]) / mean(D[k]["B"]) - 1) for k in ks]
        band = max(aa); med = st.median(rat)
        cell = "VOID (band %.2f%%)" % (100 * band) if band > 0.01 else ("PASS" if med >= 1.02 and med - 1 > band else "no gain")
        p("studio %-4s NW/B decode median %.4f per round %s, A/A band %.2f%%: %s" % (scen, med, [round(x, 4) for x in rat], 100 * band, cell))
    st_eng = rd(os.path.join(O, "job93.log"))
    p("studio engagement:", " | ".join(x.split("] ", 1)[-1] for x in st_eng.splitlines() if "studio" in x and "engagement" in x))
p("")
p("VERDICT row93 %s" % (verdict or "PASS (all gates)"))
print("\n".join(L))
