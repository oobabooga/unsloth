#!/usr/bin/env python3
"""Real vs planned flash-attention backward layouts, compiled attention, and a tiny Qwen3.5 SFT, per ROCm torch."""
import argparse, json, os, subprocess, sys, tempfile, traceback
from pathlib import Path

WHEELS = {
    "installed": None,
    "2.11.0+rocm7.2": (["torch==2.11.0", "torchvision==0.26.0"], "https://download.pytorch.org/whl/rocm7.2"),
    "2.12.0+rocm7.14.1": (["torch[device-gfx1151]==2.12.0+rocm7.14.1"], "https://repo.amd.com/rocm/whl-multi-arch/"),
}


def layouts():
    import itertools, torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    op = torch.ops.aten._scaled_dot_product_flash_attention_backward.default
    eff = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default
    out = {}
    def shaped(h, t):
        if t: return torch.randn(2, 93, h, 256, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        return torch.randn(2, h, 93, 256, device="cuda", dtype=torch.bfloat16)
    def compare(fn, args):
        real = fn(*args)
        mode = FakeTensorMode()
        fake = [mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args]
        with mode: plan = fn(*fake)
        r, p = [t.stride() for t in real[:3]], [t.stride() for t in plan[:3]]
        return {"match": r == p, "real": r, "planned": p}
    for combo in itertools.product((True, False), repeat=3):
        name = "".join("T" if t else "C" for t in combo)
        q, k, v = (shaped(h, t) for h, t in zip((24, 4, 4), combo))
        o, lse, cq, ck, mq, mk, seed, off, _ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, True)
        out["flash_" + name] = compare(op, (torch.ones_like(o), q, k, v, o, lse, cq, ck, mq, mk, 0.0, True, seed, off))
        try:
            q, k, v = (shaped(24, t) for t in combo)
            o, lse, seed, off = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, True)
            out["efficient_" + name] = compare(eff, (torch.ones_like(o), q, k, v, None, o, lse, seed, off, 0.0, [True, True, True, False], True))
        except Exception as e:
            out["efficient_" + name] = {"match": None, "error": str(e)[:200]}
    return out


def attention():
    """Contiguous key, transposed value: the layouts of the reported step."""
    import torch
    torch.manual_seed(0)
    r = lambda *n: torch.randn(n, device="cuda", dtype=torch.bfloat16)
    T = [r(2, 24, 93, 256), r(2, 4, 93, 256), r(2, 93, 4, 256).transpose(1, 2)]
    def f(q, k, v): return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    def grads(fn):
        l = [t.detach().requires_grad_() for t in T]; fn(*l).float().square().sum().backward(); return [t.grad.float() for t in l]
    e = grads(f); c = grads(torch.compile(f))
    return {"rel_err": [float((a - b).norm() / a.norm()) for a, b in zip(e, c)]}


def repeated_head():
    """Gemma 4 E2B: one key / value head expanded to every query head."""
    import torch
    torch.manual_seed(0)
    W = [torch.randn(128, h * 256, device="cuda", dtype=torch.bfloat16) / 12 for h in (8, 1, 1)]
    x = torch.randn(2, 93, 128, device="cuda", dtype=torch.bfloat16)
    angle = torch.randn(1, 1, 93, 256, device="cuda", dtype=torch.bfloat16)
    def f(x, angle, *w):
        q, k, v = ((x @ m).view(2, 93, -1, 256).transpose(1, 2) for m in w)
        q, k = (t * angle.cos() + t.roll(1, -1) * angle.sin() for t in (q, k))
        k, v = (t[:, :, None].expand(2, 1, 8, 93, 256).reshape(2, 8, 93, 256) for t in (k, v))
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return o.transpose(1, 2).float().square().mean()
    def grads(fn):
        l = [w.clone().requires_grad_() for w in W]; fn(x, angle, *l).backward(); return [t.grad.float() for t in l]
    e = grads(f); c = grads(torch.compile(f))
    return {"rel_err": [float((a - b).norm() / a.norm()) for a, b in zip(e, c)]}


def sft():
    import torch, unsloth
    from unsloth import FastLanguageModel
    from transformers import AutoConfig, AutoTokenizer, AutoModelForImageTextToText
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    repo = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink"
    cfg = AutoConfig.from_pretrained(repo); t = cfg.text_config
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 24, 4, 256
    t.num_hidden_layers = 2; t.layer_types = ["full_attention"] * 2
    d = tempfile.mkdtemp(); torch.manual_seed(3407)
    AutoModelForImageTextToText.from_config(cfg).to(torch.bfloat16).save_pretrained(d)
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(repo).save_pretrained(d)
    calls = {"flash_backward": 0}
    model, tok = FastLanguageModel.from_pretrained(d, max_seq_length=256, load_in_4bit=False, dtype=torch.bfloat16)
    model = FastLanguageModel.get_peft_model(model, r=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], random_state=3407)
    tk = getattr(tok, "tokenizer", tok)
    ids = tk("the quick brown fox jumps over the lazy dog " * 30)["input_ids"][:93]
    ds = Dataset.from_dict({"input_ids": [ids] * 16, "attention_mask": [[1] * 93] * 16, "labels": [ids] * 16})
    tr = SFTTrainer(model=model, processing_class=tk, train_dataset=ds, args=SFTConfig(
        output_dir=tempfile.mkdtemp(), max_steps=4, per_device_train_batch_size=2, learning_rate=1e-2, logging_steps=1,
        report_to="none", save_strategy="no", bf16=True, dataset_kwargs={"skip_prepare_dataset": True}))
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU]) as p: tr.train()
    names = {e.key: e.count for e in p.key_averages() if "attention" in e.key}
    return {"losses": [h["loss"] for h in tr.state.log_history if "loss" in h], "ops": names}


def unfixed(fn):
    import torch
    from torch._subclasses.fake_impls import op_implementations_dict as d
    d.pop(torch.ops.aten._scaled_dot_product_flash_attention_backward.default, None)
    from torch.compiler import config as cc
    if os.environ.get("KEEP_TAG") != "1":
        cc.cache_key_tag = ",".join(t for t in cc.cache_key_tag.split(",") if t != "unsloth/rocm-flash-dv-layout")
    return fn()


CASES = {"layouts": layouts, "attention": attention, "repeated_head": repeated_head, "sft": sft,
         "cache_seed_without_fix": lambda: unfixed(attention), "cache_reuse": attention}


def child(case, out):
    r = {}
    try:
        if case == "sft":
            import unsloth
        import torch, unsloth, triton
        from torch.compiler import config as cc
        r.update(torch=torch.__version__, triton=triton.__version__, unsloth=unsloth.__file__, hip=torch.version.hip,
                 arch=torch.cuda.get_device_properties(0).gcnArchName, tag=cc.cache_key_tag,
                 flash=torch.backends.cuda.flash_sdp_enabled())
        r["value"] = CASES[case]()
        r["ok"] = True
        import unsloth.import_fixes as fx
        f = getattr(fx, "_flash_backward_dv_follows_key", None)
        if f: r["probe"] = str(f.cache_info()); r["follows_key"] = f(torch.device("cuda:0"))
        r["flash_after"] = torch.backends.cuda.flash_sdp_enabled()
    except BaseException as e:
        r.update(ok=False, error=f"{type(e).__name__}: {e}"[-1500:], trace=traceback.format_exc()[-2500:])
    Path(out).write_text(json.dumps(r), encoding="utf-8")


def install(name):
    if WHEELS[name] is None: return None, None
    spec, index = WHEELS[name]
    target = Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir())) / ("wheel_" + name.replace("+", "_"))
    if not (target / "torch").exists():
        base = ["--python", sys.executable, "--target", str(target), "--index-url", index, *spec]
        import shutil
        env = {k: v for k, v in os.environ.items() if k not in ("PIP_CONSTRAINT", "UV_CONSTRAINT", "PYTHONPATH", "PIP_INDEX_URL", "UV_INDEX_URL")}
        uv = shutil.which("uv")
        if not uv:
            boot = target.parent / "uv_boot"
            subprocess.run([sys.executable, "-m", "ensurepip"], env=env, capture_output=True)
            q = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(boot), "uv"], env=env, capture_output=True, text=True)
            uv = str(boot / "bin" / "uv")
            if not os.path.exists(uv): return None, "no uv: " + (q.stdout + q.stderr)[-800:]
        if "amd.com" in index: base += ["--extra-index-url", "https://pypi.org/simple", "--index-strategy", "unsafe-best-match"]
        p = subprocess.run([uv, "pip", "install", *base], capture_output=True, text=True, env=env)
        if p.returncode: return None, (p.stdout + p.stderr)[-1500:]
    return str(target), None


def pytest_case(a, target):
    test = a.checkout / "tests" / "test_rocm_sdpa_backward_layout.py"
    if not test.exists() or "_fake_flash_backward" not in test.read_text(encoding="utf-8"): return {"ok": None, "error": "no such tests in this state"}
    pt = Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir())) / "pytest_target"
    env = {k: v for k, v in os.environ.items() if k not in ("PIP_CONSTRAINT", "UV_CONSTRAINT", "PYTHONPATH")}
    subprocess.run([sys.executable, "-m", "ensurepip"], env=env, capture_output=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(pt), "pytest"], env=env, capture_output=True)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (target, str(a.checkout), str(pt)) if p)
    env["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp()
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-o", "addopts=", "-p", "no:cacheprovider", str(test)], cwd=a.checkout, env=env, capture_output=True, text=True, timeout=1200)
    return {"ok": p.returncode == 0, "value": p.stdout.strip().splitlines()[-1:], "error": (p.stdout + p.stderr)[-2500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state"); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", type=Path)
    ap.add_argument("--subdir", default="."); ap.add_argument("--case"); ap.add_argument("--wheels", default=",".join(WHEELS))
    a, _ = ap.parse_known_args()
    if a.case: return child(a.case, a.out)
    res = {}
    for wheel in a.wheels.split(","):
        target, err = install(wheel)
        res[wheel] = {"install_error": err} if err else {}
        if err: print(wheel, "INSTALL", err, flush=True); continue
        cache = tempfile.mkdtemp()
        for case in CASES:
            env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache if case.startswith("cache") else tempfile.mkdtemp(), UNSLOTH_IS_PRESENT="1")
            parts = [p for p in (target, str(a.checkout), env.get("PYTHONPATH")) if p]
            env["PYTHONPATH"] = os.pathsep.join(parts)
            o = tempfile.mktemp(suffix=".json")
            try:
                p = subprocess.run([sys.executable, __file__, "--case", case, "--out", o], env=env, cwd=tempfile.gettempdir(), capture_output=True, text=True, timeout=1200)
                r = json.loads(Path(o).read_text()) if os.path.exists(o) else {"ok": False, "error": f"rc {p.returncode}: " + p.stderr[-1500:]}
            except subprocess.TimeoutExpired:
                r = {"ok": False, "error": "timeout"}
            res[wheel][case] = r
            r.pop("tag", None) if case != "attention" else None; print(wheel, case, json.dumps(r), flush=True)
        try: res[wheel]["pytest"] = pytest_case(a, target)
        except Exception as e: res[wheel]["pytest"] = {"ok": False, "error": repr(e)}
        print(wheel, "pytest", json.dumps(res[wheel]["pytest"]), flush=True)
    a.out.write_text(json.dumps({"wheels": res}), encoding="utf-8")


main()
