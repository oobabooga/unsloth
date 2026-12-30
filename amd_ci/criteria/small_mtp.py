"""The base launches a small Qwen3.5 without its MTP head, the PR with it, and writing is faster."""
import statistics as st

TITLE = "Small Qwen3.5 models draft with their own MTP head on Strix Halo with ROCm"
MODE = "differential"
NEEDS = ["gpu", "rocm", "nvidia", "multi_gpu"]


def _ok(o):
    return [r for r in o["loads"] if not r.get("error")]


def _med(o, key, model):
    v = []
    for r in _ok(o):
        if r["model"] == model:
            x = r[key]
            v.append(st.mean(x) if isinstance(x, list) else x)
    return st.median(v) if v else 0


def _models(o):
    return sorted({r["model"] for r in o["loads"]})


def gates(obs):
    out = []
    for n, o in obs.items():
        if n.startswith("_"):
            continue
        out.append((f"{n}: every load ran", len(_ok(o)) == len(o["loads"]) > 0, str([r.get("error") for r in o["loads"] if r.get("error")])[:500]))
        out.append((f"{n}: ROCm on gfx1151", all(r.get("backend_kind") == "unified" and "gfx1151" in r.get("archs", {}).values() for r in o["loads"]), str([(r.get("backend_kind"), r.get("archs")) for r in o["loads"][:1]])))
        out.append((f"{n}: 512 MiB stayed free", o["lowest_available_mib"] >= 512, str(o["lowest_available_mib"])))
    return out


def table(obs):
    b, h = obs["base"], obs["head"]
    rows = ["| model | measure | base | head | ratio |", "|---|---|---|---|---|"]
    for m in _models(b):
        for k in ("write_tps", "copy_tps", "four_tps", "prompt_tps"):
            x, y = _med(b, k, m), _med(h, k, m)
            rows.append(f"| {m} | {k} | {x:.1f} | {y:.1f} | {y / x if x else 0:.2f} |")
        for n, o in (("base", b), ("head", h)):
            r = next((r for r in _ok(o) if r["model"] == m), {})
            rows.append(f"| {m} | {n} launch | {r.get('spec_type')} n={r.get('draft_n_max')} c={r.get('ctx')} np={r.get('np')} | {r.get('env')} | {r.get('hash')} |")
    return "\n".join(rows)


def base_shows_defect(o):
    return all("mtp" not in (r["spec_type"] or "") for r in _ok(o))


def head_is_fixed(o):
    return all("mtp" in (r["spec_type"] or "") and r["draft_n_max"] == "2" and sum(filter(None, r["accepted"])) > 0 for r in _ok(o))
