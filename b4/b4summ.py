#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""b4summ.py OUT: bundle 4 summary (markdown) from OUT/bench/<group>/rows.jsonl + server logs + b4_status.json.
Metrics: pp512 / pp8k = server prompt tok/s; d16k = TTFT s (lower is better) and decode tok/s; d0 / chat = decode tok/s.
ratio = arm median / off median (TTFT inverted so > 1 = faster); A/A = off_aa / off on the same metric; spread = (max-min)/median of
the off arm's rounds. Text: greedy sha per (round, scenario, turn) vs the off arm of the same round."""
import glob, json, os, re, statistics as stt, sys
from collections import defaultdict

O = sys.argv[1]
P = []
w = P.append


def med(v):
    v = [x for x in v if x is not None]
    return stt.median(v) if v else None


def metric(r):
    s = r.get("scen")
    out = {}
    if s in ("pp512", "pp8k"):
        out[s] = r.get("srv_pp") or r.get("pp")
    elif s == "d16k":
        out["d16k_ttft"] = r.get("ttft"); out["d16k_dec"] = r.get("srv_dec") or r.get("dec")
    elif s == "d0":
        out["d0"] = r.get("srv_dec") or r.get("dec")
    elif s == "chat":
        out["chat_dec"] = r.get("srv_dec") or r.get("dec")
    return out


PAT = {"qsa_reserve": r"QSA pool reserve: .*unshared bound", "qsa_overflow": r"QSA pool list \d+ > unshared reserve",
       "host619_skip": r"not storing CPU weights in the host buffer of Vulkan iGPU", "vk_host_buf": r"Vulkan_Host model buffer size",
       "alloc_fail": r"(?i)failed to allocate|out of memory|ErrorDeviceLost|ErrorOutOfDeviceMemory|hipErrorOutOfMemory|abort|exceeds"}


def srvlog(d, arm, rnd):
    p = os.path.join(d, "srv_%s_r%d.log" % (arm, rnd))
    if not os.path.exists(p):
        return None
    t = open(p, encoding="utf-8", errors="replace").read()
    r = {k: len(re.findall(v, t)) for k, v in PAT.items()}
    r["cb"] = ["%s %s" % m for m in re.findall(r"(\S+) compute buffer size =\s+([\d.]+) MiB", t)][:6]
    r["ub"] = sorted(set(re.findall(r"n_ubatch\s*=\s*(\d+)", t)))
    r["model_buf"] = ["%s %s" % m for m in re.findall(r"(\S+) model buffer size =\s+([\d.]+) MiB", t)][:6]
    r["qsa_line"] = (re.findall(r"QSA pool reserve: [^\n]*", t) or [""])[0][:200]
    r["err"] = [x[-200:] for x in re.findall(r"[^\n]*(?:failed to allocate|out of memory|ErrorDeviceLost|OutOfDeviceMemory|hipErrorOutOfMemory)[^\n]*", t)][:3]
    return r


st = json.load(open(os.path.join(O, "b4_status.json"), encoding="utf-8")) if os.path.exists(os.path.join(O, "b4_status.json")) else {}
w("# bundle 4 summary (%s)\n" % st.get("os"))
w("notes: %s\n" % json.dumps(st.get("notes")))
w("bins: %s; torch_gpu: %s; hip arm source: %s; vk arm source: %s\n" % (st.get("bins"), st.get("torch_gpu"), st.get("hip_arm_src"), st.get("vk_arm_src")))
w("## Studio plan captures\n")
for k, v in (st.get("captures") or {}).items():
    if isinstance(v, dict) and "rc" in v:
        w("- %s: rc %s ub %s ctx %s\n" % (k, v.get("rc"), v.get("ubatch"), v.get("ctx")))
        for ln in v.get("studio_lines") or []:
            w("    - %s\n" % ln.strip()[-300:])
        if v.get("tail"):
            w("    - tail: %s\n" % v["tail"][-600:].replace("\n", " | "))
    else:
        w("- %s: %s\n" % (k, json.dumps(v)[:600]))
for g in sorted(glob.glob(os.path.join(O, "bench", "*"))):
    name = os.path.basename(g); rp = os.path.join(g, "rows.jsonl")
    if not os.path.exists(rp):
        continue
    rows = [json.loads(l) for l in open(rp, encoding="utf-8") if l.strip()]
    w("\n## group %s (%s)\n" % (name, json.dumps(st.get("groups", {}).get(name))))
    V = defaultdict(lambda: defaultdict(list)); TX = defaultdict(dict); PK = defaultdict(list)
    arms = []
    for r in rows:
        a = r["arm"]
        if a not in arms:
            arms.append(a)
        if r.get("status") == "ok":
            for k, v in metric(r).items():
                V[a][k].append(v)
            TX[a][(r["round"], r["scen"], r.get("turn", 0))] = r.get("sha")
        elif r.get("status") == "peak":
            PK[a].append(r)
        else:
            PK[a].append(r)
    ref = "off" if "off" in arms else ("auto" if "auto" in arms else arms[0])
    aa = ref + "_aa" if ref + "_aa" in arms else None
    keys = [k for k in ("pp512", "pp8k", "d16k_ttft", "d16k_dec", "d0", "chat_dec") if any(V[a].get(k) for a in arms)]
    w("| arm | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys) + "\n")
    for a in arms:
        cells = []
        for k in keys:
            v = [x for x in V[a].get(k, []) if x is not None]
            cells.append("%.2f [%.2f-%.2f] n%d" % (med(v), min(v), max(v), len(v)) if v else "-")
        w("| %s | %s |\n" % (a, " | ".join(cells)))
    w("\nratios vs %s (TTFT inverted; >1 = faster); A/A = %s; off spread = (max-min)/median of %s rounds\n\n" % (ref, aa, ref))
    w("| arm | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys) + "\n")
    band = {}
    for a in arms:
        cells = []
        for k in keys:
            m0, m1 = med(V[ref].get(k, [])), med(V[a].get(k, []))
            if not m0 or not m1:
                cells.append("-"); continue
            r_ = (m0 / m1) if k == "d16k_ttft" else (m1 / m0)
            cells.append("%.3f" % r_)
            if a == aa:
                band[k] = abs(r_ - 1)
        w("| %s | %s |\n" % (a, " | ".join(cells)))
    sp = {}
    for k in keys:
        v = [x for x in V[ref].get(k, []) if x is not None]
        if len(v) > 1 and med(v):
            sp[k] = (max(v) - min(v)) / med(v)
    w("\nA/A |aa/off-1| per metric: %s\n" % json.dumps({k: round(v, 4) for k, v in band.items()}))
    w("off-arm round spread per metric: %s\n" % json.dumps({k: round(v, 4) for k, v in sp.items()}))
    w("\ntext identity vs %s (same round, scenario, turn): \n" % ref)
    for a in arms:
        if a == ref:
            continue
        same = sum(1 for k, s in TX[a].items() if TX[ref].get(k) == s); tot = sum(1 for k in TX[a] if k in TX[ref])
        diff = sorted("r%d/%s/t%d" % k for k, s in TX[a].items() if k in TX[ref] and TX[ref][k] != s)
        w("- %s: %d/%d identical; differ: %s\n" % (a, same, tot, ", ".join(diff[:12])))
    w("\nload / memory / engagement per launch:\n")
    for a in arms:
        for p in PK[a]:
            sl = srvlog(g, a, p["round"]) or {}
            w("- %s r%d: %s load_s %s alive %s avail_min %s gpu_free_min %s peak %s | qsa_reserve %s overflow %s host619_skip %s vk_host_buf %s | ub %s | cb %s | model_buf %s | err %s\n" % (
                a, p["round"], p.get("status"), p.get("load_s"), p.get("alive"), p.get("avail_min_mib"), p.get("gpu_free_min_mib"), p.get("vram_mib"),
                sl.get("qsa_reserve"), sl.get("qsa_overflow"), sl.get("host619_skip"), sl.get("vk_host_buf"), sl.get("ub"), sl.get("cb"),
                sl.get("model_buf"), sl.get("err")))
        q = [srvlog(g, a, p["round"]) for p in PK[a]]
        ql = [x["qsa_line"] for x in q if x and x.get("qsa_line")]
        if ql:
            w("    - engagement line: %s\n" % ql[0])
for k in ("kld_hip", "kld_vk"):
    if k in (st.get("groups") or {}):
        w("\n## %s\n%s\n" % (k, json.dumps(st["groups"][k], indent=1)))
        kk = st["groups"][k]
        try:
            c = float(kk["256"]["mean_kld"]) if "256" in kk else float(kk[256]["mean_kld"])
            for ub in ("1024", "2048"):
                x = kk.get(ub) or kk.get(int(ub))
                if x and x.get("mean_kld"):
                    w("- KLD gate ub%s: %.6f vs 1.5 x control(ub256) %.6f -> %s; same-top %s vs control %s\n" % (
                        ub, float(x["mean_kld"]), 1.5 * c, "PASS" if float(x["mean_kld"]) <= 1.5 * c else "FAIL", x.get("same_top"),
                        (kk.get("256") or kk.get(256)).get("same_top")))
        except Exception as e:
            w("- KLD gate not computed: %s\n" % e)
sys.stdout.write("".join(P))
