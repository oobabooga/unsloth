"""Criteria: on a real AMD integrated GPU under Windows, only the PR's Studio puts the model in GPU-only memory."""
TITLE = "Idle model memory on an AMD integrated GPU (Windows, Vulkan)"
MODE = "differential"
NEEDS = ["gpu"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs):
    s = _states(obs)
    shas = {v.get("answer_sha") for v in s.values()}
    return [
        ("every state loaded and answered", all(v.get("loaded") and v.get("answer_len") for v in s.values()),
         "; ".join(f"{n}: {v['error'][-300:]}" for n, v in s.items() if v.get("error"))),
        ("only AMD integrated GPUs", all(v.get("devices") and all(d["is_igpu"] and d["type_known"] for d in v["devices"])
                                         for v in s.values()), str([v.get("devices") for v in s.values()])),
        ("at least 16 GiB fixed memory", all((v.get("fixed_bytes") or 0) >= 16 * 1024**3 for v in s.values()),
         str([v.get("fixed_bytes") for v in s.values()])),
        ("same greedy answer in every state", len(shas) == 1 and None not in shas, str(shas)),
    ]


def table(obs):
    rows = ["| state | switch | buffers | tok/s |", "|---|---|---|---|"]
    for n, v in _states(obs).items():
        rows.append(f"| {n} | {v.get('switch_in_child')} | {'<br>'.join(v.get('buffer_lines') or [])} | {v.get('tok_s')} |")
    return "\n".join(rows)


def base_shows_defect(base):
    return bool(base.get("switch_in_child")) and set(base["switch_in_child"]) == {None} and not base.get("buffer_lines")


def head_is_fixed(head):
    lines = head.get("buffer_lines") or []
    return (bool(head.get("switch_in_child")) and set(head["switch_in_child"]) == {"2"} and bool(lines)
            and all("device-local: 1, CPU-visible: 0" in x for x in lines))
