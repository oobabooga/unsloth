#!/usr/bin/env python3
"""Probe: tiny MoE models with offload_layers on this card: tokens, logits and gradients, all on the card / whole layers
streamed / (head) only the routed experts read. The core tree (unsloth) is main, plus core.diff at the head. Observes only."""
import argparse, json, os, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent / "feo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable)
    a, _ = ap.parse_known_args()
    out = a.out.resolve(); work = out.parent / f"feo_{a.state}"; shutil.rmtree(work, ignore_errors = True); work.mkdir(parents = True)
    obs = {"state": a.state, "checkout": a.checkout}
    sha = (HERE / "core_base.txt").read_text(encoding = "utf-8").strip()
    core, tgz = work / "core", work / "core.tgz"
    urllib.request.urlretrieve(f"https://codeload.github.com/unslothai/unsloth/tar.gz/{sha}", tgz)
    with tarfile.open(tgz) as t:
        top = t.getnames()[0].split("/")[0]
        t.extractall(work, members = [m for m in t.getmembers() if m.name.startswith((top + "/unsloth/", top + "/unsloth_cli/")) or m.name == top + "/pyproject.toml"], filter = "data")
    (work / top).rename(core)
    if a.state != "base":   # git ships with the runner on both systems, patch does not
        d = work / "core.diff"; d.write_bytes((HERE / "core.diff").read_bytes().replace(b"\r\n", b"\n"))
        only = ["--include=unsloth/*"]
        r = subprocess.run(["git", "apply", *only, str(d)], cwd = core, capture_output = True, text = True, env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(work)})
        obs["core_patch"] = [r.returncode, r.stderr[-400:], "def _expert_cache_on" in (core / "unsloth" / "models" / "_decode_promote.py").read_text(encoding = "utf-8")]
    shutil.copy(HERE / "cell.py", work / "cell.py")
    shutil.copy(HERE / "gguf_model.py", work / "test_gguf_packed_expert_shared_graph.py")
    for name in ("unsloth", "unsloth_zoo"):   # the packages' own import checks ask for installed metadata
        i = core / f"{name}-2026.12.99.dist-info"; i.mkdir(); (i / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 2026.12.99\n", encoding = "utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(core), a.checkout, str(work)] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]), "UNSLOTH_DECODE_EXPERT_CACHE": "1", "UNSLOTH_COMPILE_LOCATION": str(work / "cc"),
           "TINY_OUT": str(work / "tiny.json"), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATISTICS": "1"}
    env.pop("UNSLOTH_IS_PRESENT", None)
    if os.name == "nt": env["TORCHDYNAMO_DISABLE"] = "1"   # this ROCm torch for Windows has no Triton: both states run eagerly
    if subprocess.run([a.python, "-c", "import gguf"], capture_output = True).returncode:
        r = subprocess.run([a.python, "-m", "pip", "install", "-q", "gguf"], capture_output = True, text = True); obs["pip_gguf"] = [r.returncode, r.stderr[-300:]]
    with open(work / "cell.log", "wb") as f:
        try: obs["rc"] = subprocess.run([a.python, str(work / "cell.py"), "--on-path"], cwd = work, env = env, stdout = f, stderr = subprocess.STDOUT, timeout = 2400).returncode
        except subprocess.TimeoutExpired: obs["rc"] = "timeout"
    if (work / "tiny.json").is_file(): obs.update(json.loads((work / "tiny.json").read_text(encoding = "utf-8")))
    log = (work / "cell.log").read_text(encoding = "utf-8", errors = "replace"); obs["log_tail"] = log[-6000:]
    shutil.copy(work / "cell.log", out.parent / f"cell_{a.state}.log")
    shutil.rmtree(core, ignore_errors = True); tgz.unlink(missing_ok = True)
    out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")


if __name__ == "__main__":
    main()
