#!/usr/bin/env python3
"""Probe: QLoRA steps on a packed GGUF MoE model with offloaded layers, with and without kept outputs. The core tree (unsloth) is
core_base.txt at the base and core_head.txt at the head; the zoo tree is the state's own. Observes only."""
import argparse, json, os, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent / "keep"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable)
    a, _ = ap.parse_known_args()
    out = a.out.resolve(); work = out.parent / f"keep_{a.state}"; shutil.rmtree(work, ignore_errors = True); work.mkdir(parents = True)
    obs = {"state": a.state, "checkout": a.checkout}
    sha = (HERE / ("core_base.txt" if a.state == "base" else "core_head.txt")).read_text(encoding = "utf-8").strip(); obs["core_sha"] = sha
    core, tgz = work / "core", work / "core.tgz"
    urllib.request.urlretrieve(f"https://codeload.github.com/unslothai/unsloth/tar.gz/{sha}", tgz)
    with tarfile.open(tgz) as t:
        top = t.getnames()[0].split("/")[0]
        t.extractall(work, members = [m for m in t.getmembers() if m.name.startswith((top + "/unsloth/", top + "/unsloth_cli/")) or m.name == top + "/pyproject.toml"], filter = "data")
    (work / top).rename(core); tgz.unlink()
    for name in ("cell.py", "gguf_model.py"): shutil.copy(HERE / name, work / name)
    for name in ("unsloth", "unsloth_zoo"):   # the packages' own import checks ask for installed metadata
        i = core / f"{name}-2026.12.99.dist-info"; i.mkdir(); (i / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 2026.12.99\n", encoding = "utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(core), a.checkout, str(work)] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]), "UNSLOTH_COMPILE_LOCATION": str(work / "cc"),
           "KEEP_OUT": str(work / "keep.json"), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATISTICS": "1"}
    env.pop("UNSLOTH_IS_PRESENT", None)
    if subprocess.run([a.python, "-c", "import gguf, peft"], capture_output = True).returncode:   # the runner's environment has no gguf
        p = subprocess.run([a.python, "-m", "pip", "install", "-q", "gguf", "peft"], capture_output = True, text = True); obs["pip"] = [p.returncode, p.stderr[-600:]]
    with open(work / "cell.log", "wb") as f:
        try: obs["rc"] = subprocess.run([a.python, str(work / "cell.py")], cwd = work, env = env, stdout = f, stderr = subprocess.STDOUT, timeout = 2700).returncode
        except subprocess.TimeoutExpired: obs["rc"] = "timeout"
    if (work / "keep.json").is_file(): obs.update(json.loads((work / "keep.json").read_text(encoding = "utf-8")))
    obs["log_tail"] = (work / "cell.log").read_text(encoding = "utf-8", errors = "replace")[-6000:]
    shutil.copy(work / "cell.log", out.parent / f"keep_{a.state}.log")
    shutil.rmtree(core, ignore_errors = True)
    out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")


if __name__ == "__main__":
    main()
