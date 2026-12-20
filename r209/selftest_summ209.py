#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""selftest_summ209.py: summ209.summarize on synthetic r209_status.json files; exit 0 = every case gives the expected gates."""
import copy, json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summ209  # noqa: E402

HW = {"rocminfo_gfx1151": True, "regime": "prefer_gtt", "carve_out_mib": 512, "ttm_limit_mib": 102400, "kfd_vram_mib": 102400,
      "torch": {"hip": "7.2"}, "meminfo_mib": {"MemTotal": 127940}}
ROWS = [{"scen": "d0", "turn": 0, "md5": "aaa", "dec": 40.0, "srv_dec": 40.0}, {"scen": "chat", "turn": 0, "md5": "bbb", "srv_dec": 41.0},
        {"scen": "chat", "turn": 1, "md5": "ccc", "srv_dec": 41.0}, {"scen": "chat", "turn": 2, "md5": "ddd", "srv_dec": 41.0}]


def L(arm, rnd, plan, srv, engaged=0, status="ok", rows=None, **kw):
    r = {"arm": arm, "round": rnd, "status": status, "plan_load_mode": plan, "srv_load_mode": srv, "plan_engaged": engaged,
         "rows": copy.deepcopy(rows if rows is not None else ROWS), "mem": {"min_mem_avail": 30000}, "fault": 0}
    r.update(kw)
    return r


def base():
    caps = {k: {"load_mode": None, "engaged_lines": []} for k in ("Fo", "Ms", "M_nt", "O", "M_c0")}
    caps["F_c0"] = {"load_mode": "none", "engaged_lines": ["WARNING x: Linux ROCm APU carve-out spill: keeping"]}
    return {"mode": "shared", "void": [], "not_run": [], "dry": False, "fake_apu": False, "hw": copy.deepcopy(HW), "caps": caps,
            "controls": {"Fo_eq_M": True, "Ms_eq_M": True, "M_vs_F": {"--load-mode": [None, "none"], "--cache-ram": ["32703", "43570"]},
                         "O_vs_F": {}, "Mnt_vs_M": {}, "env_M_vs_F": []},
            "launches": [L("M", 0, None, "mmap"), L("F", 0, "none", "none", 1), L("M_aa", 0, None, "mmap"),
                         L("F", 1, "none", "none", 1), L("M_aa", 1, None, "mmap"), L("M", 1, None, "mmap")]}


def case_timing(fm=1.10, aa=0.0):
    s = base(); s["mode"] = "timing"; s["launches"] = []
    for r in range(3):
        for i, a in enumerate(("M", "F", "F", "M")):
            v = 40.0 * (fm if a == "F" else 1.0) * (1 + (aa if i >= 2 else 0))
            rows = [{"scen": sc, "turn": t, "md5": "m%d" % t, "srv_dec": v, "srv_pp": 900.0} for sc, t in (("d0", 0), ("chat", 0), ("pp8k", 0))]
            s["launches"].append(L(a, r, "none" if a == "F" else None, "none" if a == "F" else "mmap", int(a == "F"), rows=rows))
    return s


def mut(fn):
    s = base(); fn(s); return s


CASES = [
    ("reproduced", base(), {"verdict": "REPRODUCED", "text": "IDENTICAL"}),
    ("main_already_pins", mut(lambda s: [r.update(plan_load_mode="none", srv_load_mode="none") for r in s["launches"] if r["arm"] != "F"]),
     {"verdict": "NOT_REPRODUCED"}),
    ("control_fo", mut(lambda s: s["controls"].update(Fo_eq_M=False)), {"verdict": "VOID"}),
    ("control_ms", mut(lambda s: s["controls"].update(Ms_eq_M=False)), {"verdict": "VOID"}),
    ("not_engaged", mut(lambda s: s["launches"][1].update(plan_engaged=0)), {"verdict": "VOID"}),
    ("srv_contradicts", mut(lambda s: s["launches"][3].update(srv_load_mode="mmap")), {"verdict": "VOID"}),
    ("no_F", mut(lambda s: [r.update(status="launch_fail") for r in s["launches"] if r["arm"] == "F"]), {"verdict": "VOID"}),
    ("busy", mut(lambda s: s["launches"][0].update(status="busy_host")), {"verdict": "VOID"}),
    ("unsafe", mut(lambda s: s["launches"][1].update(status="mem_starved", starved=True)), {"verdict": "UNSAFE"}),
    ("text_mismatch", mut(lambda s: [x.update(md5="zzz") for r in s["launches"] if r["arm"] == "F" for x in r["rows"] if x["scen"] == "d0"]),
     {"verdict": "REPRODUCED", "text_prefix": "TEXT_MISMATCH"}),
    ("nondet", mut(lambda s: [x.update(md5="yyy") for x in s["launches"][2]["rows"] if x["scen"] == "d0"]),
     {"text_prefix": "NONDET"}),
    ("kld_needed", mut(lambda s: s["controls"]["M_vs_F"].update({"-ub": ["512", "2048"]})), {"text_prefix": "KLD_NEEDED"}),
    ("gfx_missing", mut(lambda s: s["hw"].update(rocminfo_gfx1151=False)), {"verdict": "VOID"}),
    ("timing_promote", case_timing(1.10), {"verdict": "REPRODUCED", "timing": "PROMOTE"}),
    ("timing_neutral", case_timing(1.01), {"timing": "NEUTRAL"}),
    ("timing_regress", case_timing(0.95), {"timing": "REGRESS"}),
    ("timing_badhost", case_timing(1.10, 0.08), {"timing": "BADHOST"}),
    ("timing_band_eats_gain", case_timing(1.03, 0.04), {"verdict": "REPRODUCED", "timing": "NEUTRAL"}),
]


def main():
    bad = 0
    for name, st, want in CASES:
        d = tempfile.mkdtemp(prefix="st209_")
        json.dump(st, open(os.path.join(d, "r209_status.json"), "w"))
        res, md = summ209.summarize(d)
        got = {"verdict": res["verdict"], "text": res["text"], "timing": (res.get("timing") or {}).get("verdict")}
        ok = all((got["text"].startswith(v) if k == "text_prefix" else got[k] == v) for k, v in want.items())
        bad += not ok
        print("%-22s %-5s %s  why=%s" % (name, "ok" if ok else "FAIL", json.dumps(got), res["why"][:2]))
    print("selftest209: %d/%d ok" % (len(CASES) - bad, len(CASES)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
