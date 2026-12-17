#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""b13csumm.py OUT: row 13c verdict (VERDICT.md + verdict.json) from OUT/b4_status.json + OUT/bench/<fam>/rows.jsonl + server logs.

Ratios: per-round paired on/off (TTFT inverted so > 1 = faster), median over rounds; A/A band per metric = median |off_aa/off - 1|,
floor 0.5%. Key prefill metrics: pp8k, d16k_ttft (pp512 reported, its A/A was 4% on bundle 4 Windows). Decode guards: d0, d16k_dec.
  VOID      engagement gate failed (argv), or no on-arm launch showed n_ubatch = the planned ub, or band(pp8k) or band(d16k_ttft) > 2%
  FAIL      a decode guard < 1 - band - 2%, a load / allocation error in the on arm, or KLD gate FAIL (ub_on mean KLD > 1.5 x ub256 control)
  PASS      max(pp8k, d16k_ttft) ratio >= 1 + band + 3%  (row 13c bar: drop if Linux HIP < +3% beyond A/A), and that metric's
            per-round on/off ratio clears 1 + band + 3% in all but at most one round (bundle 4's pp8k swung 960-1150 tok/s per launch)
With >= 4 rounds, round 0 (first, cold-file-cache launches) is dropped from every arm before pairing.
  TIE/DROP  otherwise (inside the bar): Linux HIP -> DROP per the row, Windows Vulkan -> TIE
"""
import glob, json, os, re, statistics as stt, sys
from collections import defaultdict

O = sys.argv[1]
st = json.load(open(os.path.join(O, "b4_status.json"), encoding="utf-8"))
fam = "hip" if st.get("os") == "linux" else "vk"
res = {"row": "13c", "os": st.get("os"), "gate_ok": st.get("gate_ok"), "gate": st.get("gate"), "notes": st.get("notes")}
L = ["# row 13c (o1 r58 apu-ubatch-ladder v2) AMD CI %s %s\n" % (st.get("os"), fam)]


def fin(verdict, why):
    res["verdict"] = verdict; res["why"] = why
    L.insert(1, "\n**VERDICT: %s** (%s)\n" % (verdict, why))
    open(os.path.join(O, "VERDICT.md"), "w", encoding="utf-8").write("".join(L))
    json.dump(res, open(os.path.join(O, "verdict.json"), "w", encoding="utf-8"), indent=1)
    print("".join(L)); sys.exit(0)


L.append("gate: %s\n" % json.dumps(st.get("gate"))[:2000])
if not st.get("gate_ok"):
    fin("VOID", "engagement gate failed: Studio's on argv did not take the ub raise")
rp = os.path.join(O, "bench", fam, "rows.jsonl")
if not os.path.exists(rp):
    fin("VOID", "no timing rows (%s)" % rp)
rows = [json.loads(x) for x in open(rp, encoding="utf-8") if x.strip()]


def metric(r):
    s, out = r.get("scen"), {}
    if s in ("pp512", "pp8k"):
        out[s] = r.get("srv_pp") or r.get("pp")
    elif s == "d16k":
        out["d16k_ttft"] = r.get("ttft"); out["d16k_dec"] = r.get("srv_dec") or r.get("dec")
    elif s == "d0":
        out["d0"] = r.get("srv_dec") or r.get("dec")
    elif s == "chat":
        out["chat_dec"] = r.get("srv_dec") or r.get("dec")
    return out


V = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # arm -> metric -> round -> values
for r in rows:
    if r.get("status") == "ok":
        for k, v in metric(r).items():
            if v is not None:
                V[r["arm"]][k][r["round"]].append(v)
KEYS = ("pp512", "pp8k", "d16k_ttft", "d16k_dec", "d0", "chat_dec")


ROUNDS = sorted({r["round"] for r in rows})
DROP0 = len(ROUNDS) >= 4
res["rounds"] = ROUNDS; res["dropped_round0"] = DROP0


def paired(arm, k):
    out = []
    for rnd, offv in sorted(V["off"][k].items()):
        if DROP0 and rnd == ROUNDS[0]:
            continue
        onv = V[arm][k].get(rnd)
        if offv and onv:
            a, b = stt.median(offv), stt.median(onv)
            out.append(a / b if k == "d16k_ttft" else b / a)
    return out


R, BAND, PER = {}, {}, {}
for k in KEYS:
    on, aa = paired("on", k), paired("off_aa", k)
    if on:
        R[k] = stt.median(on); PER[k] = [round(x, 3) for x in on]
    if aa:
        BAND[k] = max(0.005, stt.median([abs(x - 1) for x in aa]))
res["ratio"] = {k: round(v, 4) for k, v in R.items()}; res["band"] = {k: round(v, 4) for k, v in BAND.items()}
res["per_round"] = PER
L.append("\nrounds %s, round 0 dropped: %s\n\n| metric | on/off (median of paired rounds) | per round | A/A band |\n|---|---|---|---|\n" % (ROUNDS, DROP0))
for k in KEYS:
    L.append("| %s | %s | %s | %s |\n" % (k, "%.3f" % R[k] if k in R else "-", PER.get(k, "-"), "%.3f" % BAND[k] if k in BAND else "-"))
# runtime engagement: n_ubatch in each on-arm server log
want = str((st.get("gate") or {}).get("on_ub"))
seen, errs = [], []
for p in sorted(glob.glob(os.path.join(O, "bench", fam, "srv_on_r*.log"))):
    t = open(p, encoding="utf-8", errors="replace").read()
    seen.append(sorted(set(re.findall(r"n_ubatch\s*=\s*(\d+)", t))))
    errs += re.findall(r"[^\n]*(?:failed to allocate|out of memory|ErrorDeviceLost|OutOfDeviceMemory|hipErrorOutOfMemory)[^\n]*", t)[:2]
res["on_n_ubatch"] = seen; res["on_errors"] = errs[:4]
L.append("\non-arm server n_ubatch per launch: %s (planned %s); errors: %s\n" % (seen, want, errs[:4]))
kk = (st.get("groups") or {}).get("kld_" + fam) or {}
kl = {}
try:
    c = float((kk.get("256") or kk.get(256))["mean_kld"])
    x = kk.get(want) or kk.get(int(want))
    kl = {"ub": want, "mean_kld": float(x["mean_kld"]), "control_ub256": c, "same_top": x.get("same_top"), "pass": float(x["mean_kld"]) <= 1.5 * c}
except Exception as e:
    kl = {"error": repr(e)[:200]}
res["kld"] = kl
L.append("KLD gate: %s\n" % json.dumps(kl))
if not seen or any(want not in s for s in seen):
    fin("VOID", "the on arm's server did not run n_ubatch %s on every launch" % want)
if BAND.get("pp8k", 1) > 0.02 or BAND.get("d16k_ttft", 1) > 0.02:
    fin("VOID", "A/A band > 2%% (pp8k %.3f, d16k_ttft %.3f): host too noisy" % (BAND.get("pp8k", -1), BAND.get("d16k_ttft", -1)))
for k in ("d0", "d16k_dec"):
    if k in R and R[k] < 1 - BAND.get(k, 0.005) - 0.02:
        fin("FAIL", "decode guard %s %.3f < 1 - band - 2%%" % (k, R[k]))
if errs:
    fin("FAIL", "allocation error in the on arm")
if kl.get("pass") is False:
    fin("FAIL", "KLD ub%s %.5f > 1.5 x ub256 control %.5f" % (want, kl["mean_kld"], kl["control_ub256"]))
gain = max((R.get(k, 0) - 1 - BAND.get(k, 0.005), k) for k in ("pp8k", "d16k_ttft"))
res["gain_beyond_band"] = {"metric": gain[1], "value": round(gain[0], 4)}
bar = 1 + BAND.get(gain[1], 0.005) + 0.03
clear = sum(1 for x in PER.get(gain[1], []) if x >= bar); res["rounds_clearing_bar"] = [clear, len(PER.get(gain[1], []))]
if gain[0] >= 0.03 and clear >= len(PER.get(gain[1], [])) - 1:
    fin("PASS", "%s +%.1f%% beyond A/A, decode within band, KLD ok, n_ubatch %s engaged" % (gain[1], 100 * gain[0], want))
fin("DROP" if fam == "hip" else "TIE", "best prefill gain %s +%.1f%% beyond A/A < 3%% bar" % (gain[1], 100 * gain[0]))
