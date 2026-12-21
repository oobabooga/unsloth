#!/usr/bin/env python3
"""r264 pin, gfx1151 leg: qbench plan from plan_q4src.json arm U (Studio Qwen4 MTP3 argv, as on the R9700),
with this box's llama-server, model and ROCm library path. Arms: S (switches off), ON (GGML_HIP_TOPK_INDEXER_FUSED=1 +
GGML_HIP_FA_TILE_SPARSE_RDNA=3), S_aa (A/A repeat of S).
usage: mkplan_amd.py SRC_PLAN SERVER MODEL LD_LIBRARY_PATH PROMPTS OUT_PLAN [ROUNDS]"""
import json, sys

src, server, model, ld, prompts, out = sys.argv[1:7]
rounds = int(sys.argv[7]) if len(sys.argv) > 7 else 3
a = [x for x in json.load(open(src, encoding="utf-8"))["arms"] if x["name"] == "U"][0]
cmd = list(a["cmd"])
cmd[0] = server
cmd[cmd.index("-m") + 1] = model
assert cmd[cmd.index("--spec-draft-n-max") + 1] == "3"
assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
cmd[cmd.index("--port") + 1] = "18464"
env = {k: v for k, v in a["env"].items() if k != "LD_LIBRARY_PATH"}
env["LD_LIBRARY_PATH"] = ld
U = {"cmd": cmd, "env": env, "extra_body": a.get("extra_body"), "studio_warm": True, "port": 18464, "ready_s": 2400}
ON = {"GGML_HIP_TOPK_INDEXER_FUSED": "1", "GGML_HIP_FA_TILE_SPARSE_RDNA": "3"}


def arm(name):
    x = json.loads(json.dumps(U))
    x["name"] = name
    if name == "ON":
        x["env"].update(ON)
    if name == "FUSED":
        x["env"]["GGML_HIP_TOPK_INDEXER_FUSED"] = "1"
    if name == "F32":
        x["env"]["GGML_HIP_FA_TILE_SPARSE_RDNA"] = "3"
    return x


import os
arms = [arm(n) for n in os.environ.get("ARMS", "S,ON,S_aa").split(",")]
json.dump({"prompts": prompts, "rounds": rounds, "arms": arms}, open(out, "w", encoding="utf-8"), indent=1)
for x in arms:
    print(x["name"], {k: v for k, v in x["env"].items() if k != "LD_LIBRARY_PATH"}, " ".join(x["cmd"][1:]))
