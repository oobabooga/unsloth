#!/usr/bin/env python3
"""Probe: what Studio does when the Vulkan GPU is lost under the shipped Windows llama-server."""
import argparse, json, logging, os, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEW, OLD = "b13729-mix-8561dd4", "b12966-mix-e49c75f"
SCENARIOS = [("control", NEW), ("startup", NEW), ("typed", NEW), ("midchat", NEW), ("startup", OLD)]


def build(tag, root):
    d = root / f"llama_{tag}"
    if not (d / "llama-server.exe").exists():
        z = root / f"{tag}.zip"
        urllib.request.urlretrieve(f"https://github.com/unslothai/llama.cpp/releases/download/{tag}/app-{tag}-windows-x64-vulkan.zip", z)
        zipfile.ZipFile(z).extractall(d)
        (d / "vulkan-1.dll").write_bytes((HERE / "lost_proxy.dll").read_bytes())
    return d


def run_one(checkout, scenario, lib, home, out):
    home.mkdir(parents = True, exist_ok = True)
    inj, trig = home / "inj.txt", home / "trigger"
    os.environ.update(UNSLOTH_STUDIO_HOME = str(home), LLAMA_SERVER_PATH = str(lib / "llama-server.exe"), DL_LOG = str(inj), DL_TRIGGER_FILE = str(trig))
    if scenario in ("startup", "typed"):
        os.environ["DL_CTX_ABOVE"] = "262144"
    sys.path.insert(0, str(checkout / "studio" / "backend"))
    logging.basicConfig(level = logging.INFO)
    from core.inference import llama_cpp as lc
    obs = {"file": lc.__file__}
    spawns, exits = [], []
    real = lc.subprocess.Popen

    class P(real):
        def __init__(self, cmd, *a, **k):
            if isinstance(cmd, (list, tuple)) and "llama-server" in str(cmd[0]) and "-m" in cmd and "--port" in cmd:
                spawns.append(cmd[list(cmd).index("-c") + 1] if "-c" in cmd else None)
                exits.append(self)
            super().__init__(cmd, *a, **k)

    lc.subprocess.Popen = P
    b = lc.LlamaCppBackend()
    t = time.time()
    try:
        obs["loaded"] = b.load_model(lc.GgufLoadIntent(gguf_path = str(HERE / "tiny1m.gguf"), model_identifier = "tiny", n_ctx = 496384, max_seq_length_auto_derived = scenario != "typed"))
    except Exception as e:
        obs["load_error"] = f"{type(e).__name__}: {str(e)[:300]}"

    def chat():
        try:
            text = [x for x in b.generate_chat_completion([{"role": "user", "content": "Once upon a time"}], max_tokens = 8, temperature = 0.0) if isinstance(x, str)]
            return "OK " + (text[-1] if text else "(empty)")
        except Exception as e:
            return f"ERR {type(e).__name__}: {str(e)[:160]}"

    obs.update(load_s = round(time.time() - t, 1), effective_ctx = b._effective_context_length, healthy = b._healthy, device = [l[-120:] for l in b._stdout_lines if "Vulkan0 :" in l or "using device Vulkan0" in l][:2])
    if obs.get("loaded"):
        obs["chat1"] = chat()
        if scenario == "midchat":
            trig.touch()
            os.environ.pop("DL_TRIGGER_FILE")
            obs["chat_on_loss"] = chat()
            time.sleep(5)
            obs["chat_after"] = chat()
    obs["exit_codes"] = [p.poll() for p in exits]
    obs["spawn_ctx"] = spawns
    obs["injected"] = inj.read_text(encoding = "utf-8").splitlines() if inj.exists() else []
    b.unload_model()
    out.write_text(json.dumps(obs), encoding = "utf-8")
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--scenario")
    ap.add_argument("--lib", type = Path)
    ap.add_argument("--home", type = Path)
    a = ap.parse_args()
    if a.scenario:
        return run_one(a.checkout, a.scenario, a.lib, a.home, a.out)
    root = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or ".") / "lostprobe"
    root.mkdir(parents = True, exist_ok = True)
    obs = {"state": a.state}
    for scenario, tag in SCENARIOS:
        key = f"{scenario}@{tag.split('-')[0]}"
        part = root / f"{a.state}_{key.replace('@', '_')}"
        res = Path(str(part) + ".json")
        r = subprocess.run([sys.executable, __file__, "--state", a.state, "--checkout", str(a.checkout), "--out", str(res), "--scenario", scenario, "--lib", str(build(tag, root)), "--home", str(part)],
                           stdout = subprocess.PIPE, stderr = subprocess.STDOUT, timeout = 420)
        tail = r.stdout.decode("utf-8", "replace")[-1500:]
        obs[key] = json.loads(res.read_text(encoding = "utf-8")) if res.exists() else {"crashed": r.returncode, "tail": tail}
        print(key, json.dumps(obs[key])[:900], flush = True)
    a.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")


if __name__ == "__main__":
    main()
