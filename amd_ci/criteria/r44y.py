"""A batch of four without PyTorch: pictures one after the other, the same pixels, none lost by Stop."""
TITLE = "Batches of four in an install without PyTorch, gfx1151 (Vulkan)"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def _bad(q): return [f"{x['arm']} {x['n']} {n}: {v.get('error') or v.get('skipped')}"[:300] for x in q for n, v in x["steps"].items() if v.get("error") or v.get("skipped")] + [f"{x['arm']} {x['n']}: {x['error']}"[:300] for x in q if x.get("error")]
def _kept(x): return len((x["steps"].get("stop") or {}).get("pictures") or [])
def gates(obs):
    q = _runs(obs); h = obs.get("head") or {}
    return [("ran to the end", bool(h.get("done")) and not h.get("error"), str(h.get("error"))), ("every arm has a batch", bool(q) and all("batch1" in x["steps"] for x in q), str(_bad(q))[:900]), ("main shows the fault on a card", all(_kept(x) == 0 for x in q if x["arm"][:2] in ("MT", "MC", "ML", "MS", "MR")), str({f"{x['arm']}{x['n']}": _kept(x) for x in q}))]
def head_is_worse(base, head):
    q = _runs({"head": head}); why = _bad(q); px = {}
    why += [f"{x['arm']} {x['n']}: memory not held" for x in q if x["arm"][1] in "LR" and not (x.get("helpers_alive") and all(x["helpers_alive"]))]
    for x in q:
        for n, v in x["steps"].items():
            if n.startswith(("batch", "warm", "after")):
                for i in v.get("pictures") or []:
                    was = px.setdefault((x["arm"][1:], n, i["seed"]), i["px"])
                    if was != i["px"]: why.append(f"{x['arm']} {n} seed {i['seed']}: other pixels")
        if x["arm"][:2] in ("PT", "PC", "PL", "PS", "PR") and _kept(x) != 3: why.append(f"{x['arm']} {x['n']}: {_kept(x)} pictures after Stop")
    return bool(why), "; ".join(why)[:1500] or "same pixels, nothing lost"
def table(obs):
    o = ["| arm | step | total s | each picture at s | pixels | offload | note |", "|---|---|---|---|---|---|---|"]
    for x in _runs(obs):
        for n, v in x["steps"].items():
            i = v.get("pictures") or []
            o.append(f"| {x['arm']} {x['n']} | {n} | {v.get('total_s', v.get('s'))} | {[z['at'] for z in i] or v.get('each') or ''} | {' '.join(z.get('px', '')[:6] for z in i)} | {sorted({str(z['offload']) for z in i}) or v.get('cpu_offload')} | {str(v.get('error') or v.get('stop_at') or '')[:140].replace('|', '/')} |")
    return "\n".join(o + [""] + [f"{x['arm']} {x['n']}: `{(x.get('argv') or ['?'])[0][-420:]}`" for x in _runs(obs)])
