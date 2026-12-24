import json, os, pathlib, subprocess, sys, tarfile, urllib.request
CORE, ZOO = "ad2f5f187f4b7f155ca20448c9d20752466f04eb", "694e608b9b975e03994a07884f43778ab5a32ce5"
K = pathlib.Path("k").resolve(); K.mkdir(exist_ok = True); tarfile.open(sys.argv[1]).extractall(K, filter = "data"); d = pathlib.Path("tree").resolve(); d.mkdir(exist_ok = True)
for repo, sha in (("unsloth", CORE), ("unsloth-zoo", ZOO)):
    t = d / "x.tgz"; urllib.request.urlretrieve(f"https://codeload.github.com/unslothai/{repo}/tar.gz/{sha}", t); subprocess.run(["tar", "-xzf", str(t), "-C", str(d), "--strip-components=1"], check = True); t.unlink()
subprocess.run(["patch", "-s", "-p1", "-d", str(d), "-i", str(K / "room.diff")], check = True)
for n in ("unsloth", "unsloth_zoo"):
    i = d / f"{n}-2026.12.99.dist-info"; i.mkdir(exist_ok = True); (i / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {n}\nVersion: 2026.12.99\n")
import torch
out, bad = {}, 0
for name, repo in (("tiny", "trl-internal-testing/tiny-Qwen3MoeForCausalLM"), ("olmoe", "allenai/OLMoE-1B-7B-0924")):
    rows = []
    for a, room in (("A", "0"), ("A2", "0"), ("B", "1"), ("B2", "1")):
        f = str(pathlib.Path(f"{name}_{a}.json").resolve()); w = pathlib.Path(f"w_{name}_{a}"); w.mkdir(exist_ok = True)
        r = subprocess.run([sys.executable, str(K / "arm.py"), repo, f], cwd = w, env = {**os.environ, "ROOM": room, "PYTHONPATH": str(d), "UNSLOTH_DISABLE_STATISTICS": "1", "UNSLOTH_COMPILE_LOCATION": str(w.resolve() / "cc")}, capture_output = True, text = True)
        if r.returncode: bad = 1; print("FAILED", name, a, r.stdout[-1500:], r.stderr[-3500:], flush = True); break
        rows.append(json.load(open(f))); print(name, a, json.dumps(rows[-1]), flush = True)
    if len(rows) == 4:
        ref = torch.load(f"{name}_A.json.pt"); c = {}
        for a, x in zip(("A2", "B", "B2"), rows[1:]):
            y = torch.load(f"{name}_{a}.json.pt"); c[a] = dict(loss_max_diff = max(abs(p - q) for p, q in zip(x["loss"], rows[0]["loss"])), weights_equal = all(torch.equal(ref[n], y[n]) for n in ref), weights_max_diff = max(float((ref[n].float() - y[n].float()).abs().max()) for n in ref))
        out[name] = c; print("COMPARE with A,", name, json.dumps(c), flush = True)
rows = []
for seed in ("1", "2", "3") if os.environ.get("OPTS") else ():
    for opt in ("adamw_8bit", "adamw_4bit_unsloth"):
        f = str(pathlib.Path(f"opt_{opt}_{seed}.json").resolve()); w = pathlib.Path(f"w_{opt}_{seed}"); w.mkdir(exist_ok = True)
        r = subprocess.run([sys.executable, str(K / "arm.py"), "allenai/OLMoE-1B-7B-0924", f], cwd = w, env = {**os.environ, "ROOM": "1", "OPT": opt, "SEED": seed, "STEPS": "100", "PYTHONPATH": str(d), "UNSLOTH_DISABLE_STATISTICS": "1", "UNSLOTH_COMPILE_LOCATION": str(w.resolve() / "cc")}, capture_output = True, text = True)
        if r.returncode: bad = 1; print("FAILED", opt, seed, r.stdout[-1000:], r.stderr[-3000:], flush = True); continue
        x = json.load(open(f)); y = dict(opt = opt, seed = seed, eval_loss = x["eval_loss"], last20 = sum(x["loss"][-20:]) / 20, peak = x["peak_gib"], s = x["s_per_step"], trained = x["trained"]); rows.append(y); print("OPT", json.dumps(y), flush = True)
out["optimizers"] = rows
json.dump(out, open("aab.json", "w")); sys.exit(bad)
