import math

TITLE = "NEFTune noise versus caller width"
MODE = "differential"
NEEDS = ["gpu", "rocm", "multi_gpu", "nvidia"]


def gates(obs):
    result = []
    for name, state in obs.items():
        if name.startswith("_"):
            continue
        rows = state.get("rows", {})
        valid = len(rows) == 12 and state.get("hip") and all(
            r["cuda"] and 0 < r["grad"] < math.inf and r["restored"] == 5 for r in rows.values()
        )
        result.append((name + " GPU gradients and restoration", bool(valid), str(state.get("gpu"))))
        result.append((name + " split", rows.get("64/4/text", {}).get("local") == 16, "four shards"))
        result.append((name + " control", .995 < rows.get("64/1/text", {}).get("ratio", 0) < 1.0001, "unsplit"))
    return result


def base_shows_defect(obs):
    return obs["rows"]["64/4/text"]["ratio"] > 1.99


def head_is_fixed(obs):
    return all(.995 < r["ratio"] < 1.0001 for r in obs["rows"].values())


def table(obs):
    lines = ["| state | width / ranks / row | observed peak | ratio to bound | grad |", "|---|---|---|---|---|"]
    for name, state in obs.items():
        if not name.startswith("_"):
            for key, row in state.get("rows", {}).items():
                lines.append(f"| {name} | {key} | {row['peak']:.6f} | {row['ratio']:.6f} | {row['grad']:.6f} |")
    return "\n".join(lines)
