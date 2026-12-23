"""Criteria: an fp8-int4 QAT model trained on this GPU cannot be exported at the base and can at the head,
where the reloaded export is the trained model (KL far below the distance to the untrained one)."""
TITLE = "fp8-int4 QAT export on a real GPU, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
MODES = ("lora", "full")


def _env(o):
    u = (o or {}).get("used") or {}
    ok = bool(u.get("hip")) and bool(u.get("gpu")) and u.get("arch") == "gfx1151" and bool(u.get("plain"))
    return ok, str(u)[:300]


def gates(obs):
    out = []
    for s in ("base", "head"):
        ok, why = _env(obs.get(s))
        out.append((f"{s}: ROCm GPU and a torchao with plain fp8-int4", ok, why))
        for m in MODES:
            r = (obs.get(s) or {}).get(m) or {}
            losses = r.get("losses") or []
            out.append((f"{s} {m}: training ran and learned", len(losses) == 8 and losses[-1] < losses[0], str(losses or r)[:400]))
    return out


def base_shows_defect(o):
    return all(o[m].get("export") not in (None, "OK") for m in MODES)


def _good(r):
    c = r.get("check") or {}
    return (r.get("export") == "OK" and c.get("n_int4") == c.get("n_linear") and c.get("kl_export_vs_trained") is not None
            and c["kl_export_vs_trained"] <= 0.02 * c["kl_untrained_vs_trained"])


def head_is_fixed(o):
    return all(_good(o[m]) for m in MODES)


def state_is_fixed(name, o):
    bad = [m for m in MODES if not _good(o.get(m) or {})]
    return not bad, ", ".join(bad)


def table(obs):
    rows = ["| state | mode | export | int4 layers / linear | KL export vs trained | KL untrained vs trained | logits equal |", "|---|---|---|---|---|---|---|"]
    for s in ("base", "head", "merge"):
        for m in MODES:
            r = (obs.get(s) or {}).get(m)
            if r:
                c = r.get("check") or {}
                rows.append(f"| {s} | {m} | {str(r.get('export') or r.get('crash'))[:160]} | {c.get('n_int4')} / {c.get('n_linear')} | {c.get('kl_export_vs_trained')} | {c.get('kl_untrained_vs_trained')} | {c.get('logits_equal')} |")
        o = obs.get(s) or {}
        if "old_torchao" in o:
            rows.append(f"| {s} | full, torchao {o['installed'].get('torchao')} | {str(o['old_torchao'].get('export') or o['old_torchao'])[:200]} | warned before training: {o.get('old_torchao_warned')} | | | |")
    return "\n".join(rows)
