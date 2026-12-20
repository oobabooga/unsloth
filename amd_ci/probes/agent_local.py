"""Run on a disposable remote GPU. Keep only the pass criteria and model usage."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import argparse
import tempfile

models = ["Qwen4-35B-A3B-GGUF","Qwen3.5-9B-MTP-GGUF","gemma-4-E4B-it-GGUF","Qwen3.8-27B-GGUF","Muse-Glimmer-1.5-30B-GGUF"]
def read_result(out):
    for line in reversed(out.splitlines()):
        line = line[line.find("{"):]
        try:
            obj, _ = json.JSONDecoder().raw_decode(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("type") == "result":
            return obj
    raise ValueError("Missing Claude result object")

ap=argparse.ArgumentParser()
ap.add_argument("--state")
ap.add_argument("--out",type=Path)
ap.add_argument("--checkout",type=Path)
ap.add_argument("--index",type=int,default=0)
opts=ap.parse_args()
model = "unsloth/" + models[opts.index]
model += ":uD-Q4_K_XL" if "Qwen3.8" in model else ":UD-Q4_K_XL"
print("Model accuracy test", model, flush=True)
with tempfile.TemporaryDirectory(dir=os.environ['RUNNER_TEMP']) as tmp:
    base = Path(tmp)
    repo, home = opts.checkout.resolve(), base / "studio"
    work = base / "project"
    work.mkdir()
    env = {k: v for k,v in os.environ.items() if not any(s in k for s in ("TOKEN", "KEY", "SECRET", "CLAUDE", "ANTHROPIC", "UNSLOTH_"))}
    env.update(HOME=tmp, UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_LLAMA_CPP_BACKEND="rocm",
               UNSLOTH_SKIP_AUTOSTART="1", HF_HOME=str(opts.out.resolve().parents[2]/"agent_hf"), HF_DOWNLOAD_OK="1",
               PATH=f"{base}/package:{tmp}/.local/bin:{env['PATH']}")
    def run(*args, cwd=base, seconds=1200):
        with (base/"stdout.log").open("w+") as f:
            proc = subprocess.Popen(args,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=f,
                                    stderr=subprocess.STDOUT,start_new_session=True)
            try:
                proc.wait(timeout=seconds)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    proc.wait(timeout=30)
            f.seek(0)
            out = f.read()
            if proc.returncode:
                for line in out.splitlines()[-18:]:
                    if not re.search("key|token|password|secret|authorization|bearer|login|http[s]?://",line,re.I):
                        print(line[:240])
                raise RuntimeError(f"{Path(args[0]).name} exited {proc.returncode}")
            return out
    print("Installing Studio",flush=True)
    run("bash","install.sh","--local","--no-torch",cwd=repo)
    run("curl","-fsSL","--retry","3","https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/-/claude-code-linux-x64-2.1.353.tgz","-o","client.tgz")
    run("tar","xzf","client.tgz")
    print(run("claude","--version").strip(),flush=True)
    (work/"award.txt").write_text("Fictional Harbor Awards. Draft Best Duo: North Street. Final corrected Best Duo: Mira and Sol. Best Solo: Lea. Confirmation code: JUNE-372.\n")
    cli = str(home/"unsloth_studio"/"bin"/"unsloth")
    if opts.state == "base":
        filename = models[opts.index].removesuffix("-GGUF").removesuffix("-MTP")+"-UD-Q4_K_XL.gguf"
        print("Warming the accuracy fixture on the remote runner", filename, flush=True)
        run(str(Path(cli).with_name("python")), "-c",
            "from huggingface_hub import hf_hub_download; import sys; hf_hub_download(sys.argv[1], sys.argv[2])",
            model.split(":")[0], filename, seconds=1500)
    try:
        print("Loading and testing read and correction",flush=True)
        out = run(cli,"start","claude","--model",model,"--print","--output-format","json",
                  "--tools=Read","--allowedTools=Read","--max-turns","4",
                  "Read the local file "+str(work/"award.txt")+" with Read. Report only the final corrected Best Duo and confirmation code.",
                  cwd=work,seconds=2100)
        result = read_result(out)
        text = result.get("result","").lower()
        usage = result.get("modelUsage",{})
        windows = {k: v.get("contextWindow") for k,v in usage.items()}
        checks = dict(correct=all(x in text for x in ("mira","sol","june-372")) and "north street" not in text,
                      tools=result["num_turns"]>=2,success=not result["is_error"],window=bool(windows) and all(windows.values()))
        print("ACCURACY",model,checks,windows,result["num_turns"],result.get("stop_reason"),result.get("subtype"),flush=True)
        offload=False
        for p in home.rglob('*.log'):
            raw=p.read_text(errors="replace")
            if re.search(r'offloaded [1-9][0-9]*/[0-9]+ layers to GPU|(?:ROCm|HIP|Vulkan)0 model buffer size\s*=\s*[1-9]',raw,re.I):
                offload=True
        opts.out.write_text(json.dumps(dict(model=model, windows=windows, checks=checks, turns=result["num_turns"], offload=offload)))
    finally:
        run(cli,"studio","stop",seconds=60)
