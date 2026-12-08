#!/usr/bin/env python3
"""onrun.py --bin LLAMA_SERVER --new SHARD1 --old SHARD1 --out DIR [--extra "..."] [--rounds 2]
Qwen4-35B-A3B MTP old head vs new head on one backend: OLD-n2, NEW-n1, NEW-n2, NEW-n3, AA-NEW-n2; T 0.6 / top_p 0.95 / top_k 20,
thinking on (preserve_thinking), probabilistic draft sampling; 6 prompts x 512 tokens at d0 + one ~16.5K-token prompt per launch,
fresh server per launch, rotated rounds (mtpbench.py). Studio-like template argv (4 slots, 131072 ctx, --fit on, -ub 1024,
--fit-target 1216, --kv-unified, f16 KV, no expert cache). Unified-memory AMD (Strix Halo gfx1151). Standard library only."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mtpbench  # noqa: E402
import detect_mtp_version as dv  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("--bin", "--new", "--old", "--out"):
    ap.add_argument(k, required=True)
ap.add_argument("--extra", default="")
ap.add_argument("--rounds", type=int, default=2)
a = ap.parse_args()
hn, ho = dv.classify(a.new), dv.classify(a.old)
print("detect new:", hn, "old:", ho, flush=True)
if hn != "new" or ho != "old":
    sys.exit("DETECT_FAIL")
base = ["--host", "127.0.0.1", "--port", "18431", "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "131072",
        "--ubatch-size", "1024", "--fit", "on", "--metrics", "--kv-unified", "--fit-target", "1216", "--jinja", "--verbosity", "4",
        "--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": true}'] + a.extra.split()
mtp = lambda n: ["--spec-type", "draft-mtp", "--spec-draft-sampling", "probabilistic", "--spec-draft-n-max", str(n)]
arms = [("OLD-n2", a.old, 2), ("NEW-n1", a.new, 1), ("NEW-n2", a.new, 2), ("NEW-n3", a.new, 3), ("AA-NEW-n2", a.new, 2)]
os.makedirs(a.out, exist_ok=True)
plan = {"rounds": a.rounds, "arms": [{"name": n, "cmd": [a.bin, "-m", m] + base + mtp(d), "port": 18431, "sampling": "t06",
                                      "ready_s": 1800} for n, m, d in arms]}
json.dump(plan, open(os.path.join(a.out, "plan.json"), "w"), indent=1)
print("argv NEW-n2:", " ".join(plan["arms"][2]["cmd"]), flush=True)
mtpbench.run(os.path.join(a.out, "plan.json"), os.path.join(a.out, "p"))
mtpbench.summ(os.path.join(a.out, "p"), True)
print("=== ONRUN DONE ===", flush=True)
