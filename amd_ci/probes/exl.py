import argparse, asyncio, json, os, sys, tempfile
from pathlib import Path
from unittest.mock import patch

p = argparse.ArgumentParser()
for name in ("checkout", "out", "state"):
    p.add_argument("--" + name)
a = p.parse_args()
root = Path(a.checkout).resolve() / "studio" / "backend"
sys.path.insert(0, str(root))
with tempfile.TemporaryDirectory() as d:
    os.environ.update(UNSLOTH_STUDIO_HOME=d, HF_HUB_OFFLINE="1")
    from routes import inference as route
    from core.inference import engine_install
    from models.inference import ValidateModelRequest
    from fastapi import HTTPException
    assert Path(route.__file__).resolve() == root / "routes/inference.py"
    folder = Path(d) / "Tiny-Qwen3-EXL3"
    folder.mkdir()
    meta = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], hidden_size=32,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, vocab_size=128)
    obs = dict(platform=engine_install.gpu_platform(), reason=engine_install.support_reason("tabbyapi"))
    for method in ("plain", "exl3"):
        if method == "exl3":
            meta["quantization_config"] = {"quant_method": method}
        (folder/"config.json").write_text(json.dumps(meta), encoding="utf-8")
        ident = str(folder)
        req = ValidateModelRequest(model_path=ident)
        with patch.object(route,"_resolve_model_identifier_for_request",return_value=(ident,ident,False)):
            try:
                response = asyncio.run(route.validate_model(req, current_subject="test-user"))
                obs[method] = [200, response.valid, str(response.managed_engine_offer)]
            except HTTPException as e:
                obs[method] = [e.status_code, e.detail]
    if a.state != "local":
        import torch
        obs["device"] = torch.cuda.get_device_name(0)
        obs["gpu"] = torch.ones(2, device="cuda").sum().item()
    print(obs)
    Path(a.out).write_text(json.dumps(obs), encoding="utf-8")
