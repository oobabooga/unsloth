#!/usr/bin/env python3
"""Probe: small coding and look-up tasks, headless, on llama-server: the program's old build (base) against its new build (head). Observes only."""
import argparse, glob, gzip, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--run", default=""); a = ap.parse_args()
os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", "")
from compact_model_eval import pin_llama_cpp
from huggingface_hub import hf_hub_download
import re
server = sorted(glob.glob(os.path.join(pin_llama_cpp(), "**", "llama-server"), recursive=True))[0]; os.environ.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(a.out.parent))) / "hf"))
model = hf_hub_download(a.repo, a.file)
for i in range(2, int((re.search(r"-00001-of-(\d{5})", a.file) or [0, 1])[1]) + 1): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{i:05d}-of-"))
packed = HERE / f"program_{a.state}.gz"; more = []
if not packed.exists(): packed = HERE / "program_base.gz"; more = ["--seeds", "3,4"]  # one build only: other seeds of it
b = a.out.resolve().parent / f"program_{a.state}"; b.write_bytes(gzip.decompress(packed.read_bytes())); b.chmod(0o755)
d = a.out.resolve().parent / f"runs_{a.state}"; log = a.out.resolve().with_suffix(".log.txt")
a.run = {"@big": '--seeds 1,2 --think 1 --limit 1200 --budget-min 95 --sampling {"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0}', "@accbig": '--seeds 11,12,13,14,15,16,17,18 --claimed 0 --think 1 --limit 1200 --budget-min 95 --sampling {"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0}', "@acc": "--seeds 11,12,13,14,15,16,17 --claimed 0 --budget-min 95", "@accthink": '--seeds 11,12,13,14,15 --think 1 --claimed 0 --limit 900 --budget-min 95 --sampling {"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":1.5}', "@l8": "--seeds 11,12,13,14,15,21,22,23,24 --claimed 0 --budget-min 105", "@l8think": '--seeds 11,12,13,14,15,21,22 --think 1 --claimed 0 --limit 900 --budget-min 115 --sampling {"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":1.5}', "@quick": "--tasks sum,find,log --seeds 11,12,13,14,15,16,17 --claimed 0 --budget-min 60", "@small": "--seeds 1,2,3 --claimed 0", "@smallthink": '--seeds 1,2 --think 1 --claimed 0 --limit 900 --budget-min 95 --sampling {"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":1.5}'}.get(a.run, a.run)
with open(log, "w") as f: rc = subprocess.run([sys.executable, str(HERE / "mimir_run.py"), "--binary", str(b), "--server", server, "--model", model, "--out", str(d)] + a.run.split() + more, stdout=f, stderr=subprocess.STDOUT).returncode
t = log.read_text(errors="replace"); print(t[-6000:]); b.unlink()
a.out.write_text(json.dumps({"state": a.state, "rc": rc, "setup": [a.repo, a.file, a.run], "rows": [json.loads(x[4:]) for x in t.splitlines() if x.startswith("ROW ")]}, ensure_ascii=False))
