"""G949 job: install unsloth + zoo at pinned commits, then run the plan's arms (each a fresh process), repeat arms
interleaved (packed, int8, packed, int8, ...). Prints one ROW line per run and a SUMMARY at the end.

python job.py --plan t4|5090 [--no-install] [--python PY]"""
import argparse, json, os, subprocess, sys, time

U = "28b96ff483d72c39bba9b2a7fad5d3e89027f446"
Z = "9f9f0135d3e4637669e9a3710bdc4660f97207d6"
ap = argparse.ArgumentParser()
ap.add_argument("--plan", required = True)
ap.add_argument("--no-install", action = "store_true")
ap.add_argument("--only", default = "")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
G = ("unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q4_K_M.gguf")
G8 = ("unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q8_0.gguf")
GI2 = ("unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-UD-IQ2_M.gguf")
Q4 = ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")
Q8B = ("unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf")
big = Q8B if a.plan in ("5090", "g4") else Q4
# (group, model, extra args, repeats, arms)
PLAN = [
    ("acc_g_q4k", G, ["--acc"], 1, ["int8"]),
    ("acc_g_q80", G8, ["--acc"], 1, ["int8"]),
    ("acc_g_iq2m", GI2, ["--acc"], 1, ["int8"]),
    ("acc_big", big, ["--acc"], 1, ["int8"]),
    ("g_2x2048", G, ["--bs", "2", "--seq", "2048", "--steps", "25"], 3, ["packed", "int8"]),
    ("g_1x512", G, ["--bs", "1", "--seq", "512", "--steps", "25"], 3, ["packed", "int8"]),
    ("big_2x2048", big, ["--bs", "2", "--seq", "2048", "--steps", "20"], 3, ["packed", "int8"]),
    ("big_1x512", big, ["--bs", "1", "--seq", "512", "--steps", "25"], 2, ["packed", "int8"]),
    ("auto_g", G, ["--bs", "2", "--seq", "2048", "--steps", "6"], 1, ["auto"]),
    ("auto_big", big, ["--bs", "2", "--seq", "2048", "--steps", "6"], 1, ["auto"]),
]
if a.plan == "turing":
    # 11 GB cards: one sequence per step.
    PLAN = [(g, m, ["1" if (i > 0 and e[i - 1] == "--bs") else x for i, x in enumerate(e)], r, arms)
            for g, m, e, r, arms in PLAN for e in [e]]
if a.only:
    keep = set(a.only.split(","))
    PLAN = [p for p in PLAN if p[0] in keep]

if not a.no_install:
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    try:
        subprocess.run(["uv", "--version"], check = True, capture_output = True)
        pip = ["uv", "pip", "install", "-q", "--python", sys.executable]
    except Exception:  # noqa: BLE001
        pass
    subprocess.run(pip + ["transformers>=5.18", "trl", "peft", "accelerate", "datasets", "sentencepiece", "gguf",
                          "protobuf", "bitsandbytes>=0.50", "hf_transfer", "typer", "rich", "pydantic", "pyyaml",
                          "json5", "nest-asyncio", "structlog", "tyro", "cut_cross_entropy", "psutil", "packaging",
                          "msgspec", "regex", "safetensors", "huggingface_hub", "torchao"], check = True)
    subprocess.run(pip + ["--no-deps", "--reinstall", "--no-cache",
                          f"https://github.com/unslothai/unsloth-zoo/archive/{Z}.zip",
                          f"https://github.com/unslothai/unsloth/archive/{U}.zip"], check = True)
subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version,power.limit",
                "--format=csv"], check = False)
from huggingface_hub import hf_hub_download  # noqa: E402
for m, f in {p[1] for p in PLAN}:
    t = time.time()
    hf_hub_download(m, f)
    print(f"DL {m}/{f} {time.time() - t:.0f}s", flush = True)
rows = []
t_all = time.time()
for group, (m, f), extra, reps, arms in PLAN:
    for r in range(reps):
        for arm in arms:
            out = os.path.abspath(f"g949_{group}_{arm}_r{r}.json")
            cmd = [sys.executable, "-u", os.path.join(here, "run.py"), "--arm", arm, "--model", m, "--file", f,
                   "--out", out] + extra
            t = time.time()
            p = subprocess.run(cmd, capture_output = True, text = True)
            row = {"group": group, "arm": arm, "rep": r, "rc": p.returncode, "wall_s": round(time.time() - t, 1)}
            if os.path.exists(out):
                d = json.load(open(out))
                d.pop("step_s_all", None)
                row.update(d)
            if p.returncode or not os.path.exists(out):
                print(p.stdout[-2500:] + "\n--- stderr ---\n" + p.stderr[-5000:], flush = True)
            else:
                lines = [l for l in (p.stdout + p.stderr).splitlines() if "Unsloth:" in l and
                         ("int8" in l or "GGUF" in l)]
                row["unsloth_lines"] = lines[-6:]
            print("ROW", json.dumps(row), flush = True)
            rows.append(row)
print(f"TOTAL_WALL {time.time() - t_all:.0f}s", flush = True)
summ = {}
for row in rows:
    if "step_s_median" in row:
        summ.setdefault(f"{row['group']}/{row['arm']}", []).append(round(row["step_s_median"], 4))
for k, v in summ.items():
    print("SUMMARY", k, v, f"median={sorted(v)[len(v) // 2]}", f"spread={(max(v) - min(v)) / min(v) * 100:.1f}%",
          flush = True)
json.dump(rows, open("g949_rows.json", "w"), indent = 1)
print("JOB_DONE", flush = True)
