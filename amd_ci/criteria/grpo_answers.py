# SPDX-License-Identifier: AGPL-3.0-only
TITLE = "Studio GRPO Parquet scores and policy update"
MODE = "differential"
NEEDS = ["gpu", "rocm"]
REWARDS = ["numeric_match", "exact_match"]

def gates(obs):
    return [(state, bool(row.get("hip") and row.get("gpu") and
                         all(row[k]["delta"][0][0] > 0 > row[k]["delta"][0][1] for k in REWARDS)),
             row.get("gpu","missing")) for state,row in obs.items() if not state.startswith("_")]

def table(obs):
    return "\n".join(f"{state} {row}" for state,row in obs.items() if not state.startswith("_"))

def base_shows_defect(row):
    return row["refs"] == ["4",""] and bool(row["warning"]) and all(
        row[k]["scores"] == [1,0,0,0] and row[k]["delta"][1] == [0,0] for k in REWARDS)

def head_is_fixed(row):
    return row["refs"] == ["4","6"] and row["warning"] is None and all(
        row[k]["scores"] == [1,0,1,0] and row[k]["delta"][1][0] > 0 > row[k]["delta"][1][1] for k in REWARDS)
