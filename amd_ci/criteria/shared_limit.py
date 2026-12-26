"""One large model on a 128 GB Strix Halo that shares its RAM: base aborts, head starts at once, set contexts stay."""
TITLE = "Vulkan load past the shared memory limit, Windows, gfx1151"
MODE = "differential"
NEEDS = ["gpu", "windows"]

def flag(argv, *names):
    return next((argv[i + 1] for i, x in enumerate(argv[:-1]) if x in names), None)

def first(o, case):
    s = o["cases"][case].get("starts") or []
    return s[0]["argv"] if s else []

def clean(o, case):
    c = o["cases"][case]
    return bool(c.get("loaded")) and len(c.get("starts") or []) == 1

def gates(obs):
    out = []
    for n, o in obs.items():
        if n.startswith("_"):
            continue
        cases = o.get("cases") or {}
        bad = [k for k, c in cases.items() if c.get("probe_error") or c.get("rc") != 0]
        out.append((f"{n}: every case ran", len(cases) == 5 and not bad, ", ".join(bad) or str(len(cases))))
        pc = (cases.get("auto_1") or {}).get("pc") or {}
        out.append((f"{n}: 128 GB PC with little set aside", 120000 <= (pc.get("ram_mib") or 0) < 136000 and 0 < pc.get("own_mib", 0) < 9000, str(pc)[:500]))
        out.append((f"{n}: the small model starts", bool(cases) and not bad and clean(o, "small_auto"), ""))
    return out

def table(obs):
    rows = ["| state | case | asked | -c | slots | starts (exit) | loaded | s | GPU MiB, all programs |", "|---|---|---|---|---|---|---|---|---|"]
    for n, o in obs.items():
        for k, c in (o.get("cases") or {}).items() if not n.startswith("_") else ():
            argv = first(o, k)
            rows.append(f"| {n} | {k} | {c.get('asked')} | {flag(argv, '-c', '--ctx-size')} | {flag(argv, '--parallel', '-np')} | "
                        f"{[s['exit'] for s in c.get('starts') or []]} | {c.get('loaded')} | {c.get('seconds')} | {c.get('held_after_mib')} |")
    return "\n".join(rows)

def base_shows_defect(o):
    runs = [(o["cases"][k].get("starts") or [{}])[0].get("exit") for k in ("auto_1", "auto_2")]
    return all(e not in (None, 0) for e in runs)

def head_is_fixed(o):
    kept = all(flag(first(o, f"user_{n}"), "-c", "--ctx-size") == str(n) for n in (131072, 900000))
    return clean(o, "auto_1") and clean(o, "auto_2") and clean(o, "user_131072") and kept

def state_is_fixed(name, o):
    return head_is_fixed(o), ""
