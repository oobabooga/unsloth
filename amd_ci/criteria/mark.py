"""A card check that broke is not repeated at the next start."""
TITLE = "INT8 attention: a card check that broke under Windows"
MODE = "regression"
NEEDS = []
def gates(obs):
    r = list(((obs.get("head") or {}).get("runs") or {}).values())
    if len(r) != 10: return [("ten starts ran", False, str(len(r)))]
    n = [x.get("launches") for x in r]; refused = lambda x: x.get("launches") == 0 and x.get("floor") is None and "never ended" in str(x.get("found"))
    judged = lambda x: (x.get("launches") or 0) > 0 and "True" in str((x.get("found") or {}).get("ok")) and "started" in str(x.get("marks_after")) and "until" not in str(x.get("marks_after"))
    return [("no start had an error of its own", not any(x.get("error") for x in r), str([x.get("error") for x in r if x.get("error")])[-600:]),
            ("the store works on this Windows card", all(x.get("store_usable") and x.get("platform") == "win32" for x in r), str(n)),
            ("a healthy check runs and leaves no mark", judged(r[0]), str(r[0].get("found"))),
            ("the next start takes the stored result", r[1].get("floor") == r[0].get("floor") and 0 < r[1].get("launches", 0) < n[0], str(r[1].get("found"))),
            ("the process really died in the check", r[2].get("rc") == 41 and r[8].get("rc") == 41, ""),
            ("after a death two starts keep the standard attention and launch nothing", refused(r[3]) and refused(r[4]), str(r[3].get("found"))),
            ("a week later the check runs again", judged(r[5]), str(r[5].get("found"))),
            ("after an exception: refused in that start and the next", r[6].get("floor") is None and n[6] > 0 and refused(r[7]), str(r[6].get("found"))),
            ("without the guard the kernel is launched again after a death", (n[9] or 0) > 0, str(n[9]))]
def head_is_worse(base, head): return False, "judged by the gates"
def table(obs):
    o = ["| start | exit | launches | floor | result |", "|---|---|---|---|---|"]
    for k, x in ((obs.get("head") or {}).get("runs") or {}).items(): o.append(f"| {k} | {x.get('rc')} | {x.get('launches')} | {x.get('floor')} | {str(x.get('found') or x.get('error'))[:160]} |")
    return "\n".join(o)
