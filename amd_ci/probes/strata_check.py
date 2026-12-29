import argparse
import json
import sys
import tempfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout", type=Path)
p.add_argument("--out", type=Path)
p.add_argument("--cpu", action="store_true")
a = p.parse_args()
backend = (a.checkout / "studio/backend").resolve()
sys.path.insert(0, str(backend))
from core.inference import engine_strata as s

assert Path(s.__file__).resolve().is_relative_to(backend)
gpu = 0
if not a.cpu:
    import torch
    gpu = torch.cuda.current_device()
    assert torch.arange(5,device=f"cuda:{gpu}").sum().item() == 10
q = "UD-IQ4_XS"
first = f"Qwen4-35B-A3B-{q}-00001-of-00002.gguf"
with tempfile.TemporaryDirectory() as t:
    root = Path(t)
    env = root / "env-current"
    legacy = s._original_data_dir(env, sys.platform == "win32")
    lib = root / s.STRATA_CACHE_DIR
    s._cached_build = lambda *args: None
    local = lib / "models" / s._FAMILY
    local.mkdir(parents=True)
    (local / first).write_bytes(b"GGUF")
    (local / s._TABLE).write_bytes(b"gg")
    if isinstance(s._QWEN4_BUILDS, dict):
        s._QWEN4_BUILDS[q] = 4
        s._TABLE_BYTES = 2
    opts = {"gguf_file": f"{q}/{first}", "mtp":"off"}
    launch = s.Launch(env, "", s.QWEN4_REPO, 41000, "", 2048, [gpu], root, options=opts, model_data_dir=lib, hub_cache=root)
    def observe():
        try:
            argv = s.Strata().command(launch).argv
        except ValueError as e:
            if "no longer available" in str(e):
                return "refused"
            raise
        assert str(argv[argv.index("--gpu")+1]) == str(gpu)
        if "--model-path" not in argv:
            return "catalog"
        return "local" if argv[argv.index("--model-path")+1] == local else "wrong"
    result = {"manual": observe(), "platform": sys.platform}
    opts["strata_local_only"] = True
    result["reload"] = observe()
    other = legacy / "models" / s._FAMILY
    other.mkdir(parents=True)
    (other / first).write_bytes(b"GGUF")
    result["incomplete_first"] = observe()
    (local / s._TABLE).unlink()
    result["removed"] = observe()
    print(a.state, result)
    a.out.write_text(json.dumps(result),encoding="utf-8")
