"""The text encoder of the native engine in 4, 8 and 16 bits."""
TITLE = "Text encoder in 4, 8 and 16 bits without PyTorch, gfx1151 (Vulkan)"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(o): return (o or {}).get("runs") or []
def _bad(q): return [f"{x['arm']} {x['n']} {n}: {v.get('error') or v.get('skipped')}"[:300] for x in q for n, v in x["steps"].items() if v.get("error") or v.get("skipped")] + [f"{x['arm']} {x['n']}: {x['error']}"[:300] for x in q if x.get("error")]
WANT = {"4": "Q4_K", "8": "Q8_0", "16": "BF16"}
def gates(obs):
    h = obs.get("head") or {}; q = _runs(h)
    return [("ran to the end", bool(h.get("done")) and not h.get("error"), str(h.get("error"))), ("every arm drew its pictures", bool(q) and all("same" in x["steps"] for x in q) and not _bad(q), str(_bad(q))[:900]),
            ("every arm used its encoder file on the card engine", bool(q) and all(WANT[x["arm"].split(":")[1]] in next(iter((x.get("argv") or [""])[0].split("--llm ")[1:]), "").split(" ")[0] and x["steps"]["load"].get("device") == "vulkan" for x in q), str([(x.get("argv") or ["?"])[0][-500:] for x in q])[:900])]
def head_is_worse(base, head): return False, "a measurement"
def table(obs):
    o = ["| arm | step | seconds | encode | sampling | pixels | card MiB | RAM MiB | note |", "|---|---|---|---|---|---|---|---|---|"]
    for x in _runs(obs.get("head")):
        for n, v in x["steps"].items(): m = v.get("now") or {}; o.append(f"| {x['arm']} {x['n']} | {n} | {v.get('seconds', v.get('s'))} | {' '.join(map(''.join, v.get('encode') or []))} | {' '.join(map(''.join, v.get('sampling') or []))} | {v.get('px', '')[:6]} | {m.get('card')} | {m.get('RssAnon')} | {str(v.get('error') or v.get('device') or '')[:140].replace('|', '/')} |")
        o.append(f"| {x['arm']} {x['n']} | peak | | | | | {x.get('peak_mib', {}).get('card')} | {x.get('peak_mib', {}).get('RssAnon')} | read {x.get('read_gib_s')} |")
    return "\n".join(o + [""] + [f"{x['arm']} {x['n']}: `{(x.get('argv') or ['?'])[0][-420:]}`" for x in _runs(obs.get("head"))])
