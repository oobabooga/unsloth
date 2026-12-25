#!/usr/bin/env python3
"""Observe: are models freed after Studio has started? (a) in a process that loads its own LoRA models, the notebook flow;
(b) in the Studio server itself, over many image model loads and unloads. criteria/gc_freeze.py judges."""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(argv, log, timeout):
    with open(log, "w", encoding="utf-8") as f:
        try:
            rc = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env={**os.environ, "PYTHONUTF8": "1"}).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    print(f"--- {Path(log).name} rc={rc}\n" + "\n".join(x[:300] for x in text.splitlines()[-25:]), flush=True)
    return rc, text[-1500:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cycles", type=int, default=30)
    a = ap.parse_args()
    repo = str(Path(a.checkout).resolve())
    work = Path(tempfile.mkdtemp(prefix=f"gc_{a.state}_", dir=os.environ.get("RUNNER_TEMP") or None))
    obs = {"state": a.state}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    port = {"base": 18810, "head": 18820}.get(a.state, 18830)
    arms = {"base": ["base"], "head": ["fixed", "submitted"]}.get(a.state, ["fixed"])
    for i, arm in enumerate(arms):
        out = work / f"nb_{arm}.json"
        rc, tail = run([sys.executable, "-u", str(HERE / "nb_gpu.py"), "--arm", arm, "--repo", repo, "--home", str(work / f"nbhome_{arm}"), "--port", str(port + i), "--out", str(out)], work / f"nb_{arm}.log", 1500)
        obs[f"nb_{arm}"] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"error": f"rc {rc}", "tail": tail}
        a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    from huggingface_hub import snapshot_download
    sdxl = snapshot_download("hf-internal-testing/tiny-stable-diffusion-xl-pipe", local_dir=str(work / "tiny-stable-diffusion-xl-pipe"),
                             allow_patterns=["*.json", "*.txt", "*.model", "*.bin", "*.safetensors"], ignore_patterns=["*.onnx", "*.msgpack", "openvino*", "vae_decoder/*", "vae_encoder/*"])
    (work / "home").mkdir()
    out = work / "soak.json"
    rc, tail = run([sys.executable, "-u", str(HERE / "soak.py"), "--name", a.state, "--repo", repo, "--python", sys.executable, "--home", str(work / "soakhome"), "--sdxl", sdxl, "--out", str(out),
                    "--fakehome", str(work / "home"), "--hf_home", os.environ.get("HF_HOME") or str(work / "hf"), "--port", str(port + 5), "--chats", "0", "--gguf_cycles", "0", "--image_cycles", str(a.cycles)], work / "soak.log", 2700)
    obs["soak"] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"error": f"rc {rc}", "tail": tail}
    if not obs["soak"].get("ok"):
        log = Path(str(out) + ".server.log")
        obs["soak"]["tail"], obs["soak"]["server_tail"] = tail, log.read_text(encoding="utf-8", errors="replace")[-2500:] if log.exists() else ""
    a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
