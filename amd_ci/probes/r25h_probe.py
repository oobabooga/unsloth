#!/usr/bin/env python3
"""Probe: first compiled forward of a two-expert Wan DiT on ROCm, through Studio's own load functions.
Two blocks per expert with random weights and the real widths. Each arm is a fresh process with an empty store of
attention timings, then (``again``) a second process with the store the first one left. Observes only."""
import argparse, json, os, subprocess, sys, tempfile, time
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
p.add_argument("--arms", default = "bf16,int8"); p.add_argument("--child"); p.add_argument("--tiny", action = "store_true"); a = p.parse_args()


def child(arm):
    sys.path.insert(0, os.path.join(a.checkout, "studio", "backend"))
    import logging, types
    import torch
    res = {"arm": arm, "torch": torch.__version__, "calls": [], "restarts": [], "log": []}

    class H(logging.Handler):
        def emit(self, r):
            m = r.getMessage()
            if any(w in m for w in ("diffusion.attention", "compile", "int8_attention", "wan_fused", "weight_pitch")): res["log"].append(m[:400])
    logging.getLogger().addHandler(H()); logging.getLogger().setLevel(logging.INFO)
    logger = logging.getLogger("probe"); logger.setLevel(logging.INFO)
    from core.inference import diffusion_attention as att, diffusion_autoopt as autoopt, diffusion_speed as ds, video as V
    import diffusers, torch._dynamo.exc as dx
    from diffusers import FlowMatchEulerDiscreteScheduler, WanPipeline, WanTransformer3DModel
    res["diffusers"] = diffusers.__version__
    old = dx.RestartAnalysis.__init__
    def init(self, *x, **k):
        old(self, *x, **k); res["restarts"].append(f"{type(self).__name__}: {getattr(self, 'restart_reason', None)}"[:1500])
    dx.RestartAnalysis.__init__ = init
    from core.inference.diffusion_device import resolve_diffusion_device_target
    from core.inference.diffusion_int8_attention import resolve_policy
    from core.inference.video_families import detect_video_family
    from core.inference.video_wan_time_rows import install_for_pipe as rows
    res["file"] = att.__file__
    target = resolve_diffusion_device_target(); dev = target.torch_device; dtype = torch.bfloat16
    fam = detect_video_family("Wan-AI/Wan2.2-T2V-A14B-Diffusers"); res["family"] = fam.name
    dims = dict(num_attention_heads = 2, ffn_dim = 256, text_dim = 64) if a.tiny else dict(num_attention_heads = 40, ffn_dim = 13824, text_dim = 4096)
    def expert(seed):
        torch.manual_seed(seed)
        with torch.device(dev): m = WanTransformer3DModel(num_layers = 2, **dims)
        m = m.to(dtype).eval()
        keep = m._keep_in_fp32_modules or ()  # as from_pretrained keeps them
        for n, q in m.named_parameters():
            if any(k in n.split(".") for k in keep): q.data = q.data.float()
        return m
    pipe = WanPipeline(tokenizer = None, text_encoder = None, vae = None, scheduler = FlowMatchEulerDiscreteScheduler(), transformer = expert(0), transformer_2 = expert(1), boundary_ratio = 0.875)
    if arm.startswith("int8"):
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
        for m in (pipe.transformer, pipe.transformer_2): quantize_(m.blocks, Int8DynamicActivationInt8WeightConfig(version = 2))
    audit = autoopt.new_audit(backend = "video", family = fam)
    autoopt.install_patches(autoopt.STAGE_LOAD, pipe = pipe, target = target, family = fam, dtype = dtype, device = "cuda", speed_mode = "default", backend = "video", audit = audit, logger = logger)
    try: rows(pipe, logger = logger)
    except TypeError: pass
    views = [pipe, V._SecondDiTView(pipe)]
    for view in views:
        res.setdefault("engaged", []).append(att.apply_attention_backend(view, att.select_attention_backend(target, None, speed_active = True), logger = logger, target = types.SimpleNamespace(device = target.device, dtype = dtype), requested = None, speed_active = True, int8_policy = resolve_policy(None), fallback = att.explicit_pick_fallback(target, None, speed_active = True)))
        done = autoopt.run_speed_layer(view, target, family = fam, backend = "video", speed_mode = "default", is_gguf = False, offload_active = False, audit = audit, logger = logger, apply = lambda family, log, view = view: ds.apply_speed_optims(view, target, is_gguf = False, family = family, speed_mode = "default", cache_active = False, offload_active = False, cuda_graph_default = False, logger = log))
        res.setdefault("speed", []).append([k for k, v in done.items() if v])
    text = torch.randn(1, 512, dims["text_dim"], device = dev, dtype = dtype)
    sizes = {"81f": (21, 60, 104), "33f": (9, 60, 104)} if not a.tiny else {"81f": (21, 60, 104), "33f": (9, 60, 104)}
    if arm.startswith("int8"): sizes.pop("33f")  # its kernels build for minutes per size
    def run(name, m, size, eager = False):
        x = torch.randn(1, 16, *sizes[size], device = dev, dtype = dtype, generator = torch.Generator(dev).manual_seed(7))
        kept = [(b, b._compiled_call_impl) for b in m.blocks] if eager else []
        for b, _ in kept: b._compiled_call_impl = None
        r = {"call": name, "size": size, "eager": eager, "n_restart": len(res["restarts"])}; t = time.time()
        try:
            with torch.no_grad(): y = m(x, torch.tensor([500], device = dev), text, return_dict = False)[0].float()
            r["finite"] = bool(torch.isfinite(y).all()); r["std"] = float(y.std())
        except Exception as e:
            y = None; r["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        torch.cuda.synchronize() if dev.startswith("cuda") else None
        r["s"] = round(time.time() - t, 2); r["n_restart"] = len(res["restarts"]) - r["n_restart"]
        for b, c in kept: b._compiled_call_impl = c
        res["calls"].append(r); return y, r
    def rel(y, z, r):
        if y is not None and z is not None: r["rel_l1_eager"] = float((y - z).abs().sum() / z.abs().sum())
    for size in sizes:
        y, r = run("high 1", pipe.transformer, size)
        run("low 1", pipe.transformer_2, size)
        y, r = run("high 2", pipe.transformer, size)
        run("high 3", pipe.transformer, size)
        z, _ = run("high eager", pipe.transformer, size, True); rel(y, z, r)
    try:
        import flash_attn; res["flash_attn"] = str(flash_attn.flash_attn_func)[:120]
    except Exception as e: res["flash_attn"] = f"{type(e).__name__}: {e}"
    res["compiled"] = ds.compiled_dits_active(pipe); res["fallback"] = ds.compile_fallback_error(pipe)
    res["verdicts"] = {str(k[1:]): v for k, v in sorted(att._ROCM_FLASH_BUCKETS.items(), key = str)}
    from torch._dynamo.utils import counters
    res["breaks"] = {k[:900]: v for k, v in counters["graph_break"].items()}; res["graphs"] = int(counters["stats"]["unique_graphs"])
    return res


if a.child:
    try: out = child(a.child)
    except Exception:
        import traceback; out = {"arm": a.child, "error": traceback.format_exc()[-3000:]}
    json.dump(out, open(a.out, "w"), indent = 1, default = str); sys.exit(0)
obs = {"state": a.state, "arms": {}}
for arm in a.arms.split(","):
    store = tempfile.mkdtemp(prefix = f"r25h_{a.state}_{arm}_", dir = os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP"))
    for name in (arm, arm + "_again"):
        f = os.path.join(store, name + ".json"); env = {**os.environ, "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE", "UNSLOTH_DIFFUSION_ROCM_FLASH_CACHE_DIR": os.path.join(store, "flash")}
        try: rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--state", a.state, "--checkout", a.checkout, "--out", f, "--child", name] + (["--tiny"] if a.tiny else []), env = env, timeout = 1500).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
        obs["arms"][name] = json.load(open(f)) if os.path.exists(f) else {"error": f"no result, rc {rc}"}
        json.dump(obs, open(a.out, "w"), indent = 1)
        print(name, json.dumps(obs["arms"][name], indent = 1)[:6000], flush = True)
