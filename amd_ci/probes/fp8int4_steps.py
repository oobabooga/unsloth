"""PR 25185 on a real GPU: train fp8-int4 QAT (LoRA, full), export with save_pretrained_torchao, reload, compare.
driver:  python fp8int4_gpu_check.py HEAD_SHA            (base = merge base)
worker:  python fp8int4_gpu_check.py --worker arm mode out"""
import json, os, re, subprocess, sys, traceback
BASE = "d64a486088fc15be4835cb5f6fb33d7564972784"
REPO = "https://github.com/unslothai/unsloth"
ROOT = os.environ["PR25185_ROOT"]


def sh(cmd, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), text=True, capture_output=True, **kw)


def pip(*args):
    r = sh(["uv", "pip", "install", "-q", "--python", sys.executable, *args])
    if r.returncode:
        r = sh([sys.executable, "-m", "pip", "install", "-q", *args])
    print("pip rc", r.returncode, r.stderr[-400:], flush=True)
    return r.returncode == 0


def dense(w):
    import torch
    lo, hi = w.qdata & 0xF, (w.qdata >> 4) & 0xF
    c = torch.stack((lo, hi), -1).flatten(-2).to(torch.int8)
    c = torch.where(c > 7, c - 16, c)
    g = c.view(*c.shape[:-1], w.scale.shape[-2], -1)
    return (g * w.scale.transpose(-2, -1)[..., None]).view(w.shape)


def make_base(path):
    import torch, transformers
    from tokenizers import Tokenizer, models
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, tie_word_embeddings=False, max_position_embeddings=512)
    transformers.Qwen3ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(path)
    vocab = {f"t{i}": i for i in range(512)}
    transformers.PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="t0")),
        unk_token="t0", pad_token="t1", eos_token="t2").save_pretrained(path)


def worker(arm, mode, out):
    import unsloth, torch, transformers, torchao, inspect
    from unsloth import FastLanguageModel
    assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(os.environ["PR25185_TREE"]) + os.sep), unsloth.__file__
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    base = f"{ROOT}/tiny"
    kw = dict(max_seq_length=256, dtype=dtype, load_in_4bit=False)
    if mode in ("fullplain", "noqat"):    # transformers model, no FastLanguageModel: is a NaN the QAT step's or the loader's?
        from unsloth.models._utils import _prepare_model_for_qat
        from unsloth.save import patch_saving_functions
        model = transformers.AutoModelForCausalLM.from_pretrained(base, dtype=dtype).cuda()
        tok = transformers.AutoTokenizer.from_pretrained(base)
        if mode == "fullplain":
            model = _prepare_model_for_qat(model, "fp8-int4")
        patch_saving_functions(model)
    elif mode in ("full", "full_noqat"):
        kw["use_gradient_checkpointing"] = False
    if mode == "full_noqat":
        model, tok = FastLanguageModel.from_pretrained(base, full_finetuning=True, **kw)
    elif mode in ("fullplain", "noqat"):
        pass
    elif mode == "full":
        model, tok = FastLanguageModel.from_pretrained(base, full_finetuning=True, qat_scheme="fp8-int4", **kw) \
            if "qat_scheme" in inspect.signature(FastLanguageModel.from_pretrained).parameters \
            else FastLanguageModel.from_pretrained(base, full_finetuning=True, **kw)
        if getattr(model, "_torchao_config", None) is None:
            from unsloth.models._utils import _prepare_model_for_qat
            model = _prepare_model_for_qat(model, "fp8-int4")
    else:
        model, tok = FastLanguageModel.from_pretrained(base, **kw)
        model = FastLanguageModel.get_peft_model(model, r=8, lora_alpha=16, qat_scheme="fp8-int4",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth", random_state=3407)
    torch.manual_seed(1)
    ids = torch.randint(3, 512, (4, 96), device="cuda")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3 if mode == "lora" else 1e-4)
    model.train()
    losses, bad = [], None
    for step in range(8):
        with torch.autocast("cuda", dtype=dtype):
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        ng = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        gd = sorted({str(p.grad.dtype) for p in model.parameters() if p.grad is not None})
        opt.step()
        np_ = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
        if (ng or np_) and bad is None: bad = dict(step=step, bad_grads=len(ng), grads=ng[:4], bad_params=len(np_), params=np_[:4], grad_dtypes=gd)
        opt.zero_grad(); losses.append(round(loss.item(), 4))
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        trained = model(input_ids=ids).logits.float().cpu()
    rec = dict(arm=arm, mode=mode, tf=transformers.__version__, ao=torchao.__version__, torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0), losses=losses, nonfinite=bad)
    if mode in ("noqat", "full_noqat"):
        print("RESULT", json.dumps(rec), flush=True); return
    weights = {}                          # the int4 grid values each layer trains on, computed on this GPU
    from torchao.quantization.qat.fake_quantizer import Int4WeightFakeQuantizer
    from unsloth.models._qat_lora_merged import qat_lora_merged_weight
    root = model.base_model.model if mode == "lora" else model
    with torch.no_grad():
        for n, x in root.named_modules():
            inner = getattr(x, "base_layer", x)
            q = getattr(inner, "weight_fake_quantizer", None)
            if q is None or n.endswith("base_layer"): continue
            w = inner.weight
            if hasattr(x, "lora_A"):
                w = qat_lora_merged_weight(w, x.lora_A["default"].weight, x.lora_B["default"].weight, x.scaling["default"])
            weights[n + ".weight"] = Int4WeightFakeQuantizer._fp8_activations_forward(q, w).cpu()
    try:
        model.save_pretrained_torchao(out, tok)
        rec["export"] = "OK"
        final = out + "-torchao" if mode == "lora" else out
        rec["files"] = sorted(os.listdir(final))
        torch.save(dict(ids=ids.cpu(), trained=trained, dtype=dtype, final=final, weights=weights), out + ".ref.pt")
    except Exception as e:
        rec["export"] = f"{type(e).__name__}: {str(e)[:300]}"
    print("RESULT", json.dumps(rec), flush=True)


def kl(p, q):
    import torch
    return torch.nn.functional.kl_div(q.log_softmax(-1), p.log_softmax(-1), log_target=True, reduction="none").sum(-1).mean().item()


def check(arm, mode, out):
    """Fresh process: reload the export; run it with fake fp8 activations, and with MSLK's kernels where they exist."""
    import unsloth, torch, transformers
    from torchao.quantization import Int4Tensor
    from unsloth.models._utils import _prepare_model_for_qat
    ref = torch.load(out + ".ref.pt", weights_only=False)
    ids, trained = ref["ids"].cuda(), ref["trained"]
    m = transformers.AutoModelForCausalLM.from_pretrained(ref["final"], device_map={"": 0})
    q = {n: p for n, p in m.named_parameters() if isinstance(p, Int4Tensor) or isinstance(p.data, Int4Tensor)}
    rec = dict(arm=arm, mode=mode, n_int4=len(q), n_linear=sum(isinstance(x, torch.nn.Linear) for x in m.modules()))
    want = ref["weights"]
    rec["weights_same_layers"] = sorted(want) == sorted(q)
    rec["weights_layers_not_equal"] = [n for n in q if n not in want or not torch.equal(dense(q[n]).to(want[n].dtype).cpu(), want[n])]
    twin = transformers.AutoModelForCausalLM.from_pretrained(f"{ROOT}/tiny", dtype=ref["dtype"]).cuda()
    state = {n: (dense(p).to(ref["dtype"]) if n in q else p.data.to(ref["dtype"])) for n, p in m.named_parameters()}
    raw = transformers.AutoModelForCausalLM.from_pretrained(f"{ROOT}/tiny", dtype=ref["dtype"]).cuda()
    with torch.no_grad():
        for n, p in twin.named_parameters(): p.copy_(state[n])
    twin = _prepare_model_for_qat(twin, "fp8-int4").eval()
    for x in twin.modules():
        if hasattr(x, "weight_fake_quantizer"): x.weight_fake_quantizer = None   # torchao 0.17 has no `enabled`: it would quantize twice
    with torch.no_grad(), torch.autocast("cuda", dtype=ref["dtype"]):
        e = twin(input_ids=ids).logits.float().cpu()
    rec["kl_export_vs_trained"] = kl(trained, e)
    rec["logits_equal"] = bool(torch.equal(trained, e))
    rec["max_logit_diff"] = (trained - e).abs().max().item()
    rec["kl_untrained_vs_trained"] = kl(trained, raw(input_ids=ids).logits.detach().float().cpu())
    cap = torch.cuda.get_device_capability()
    try:
        import mslk
        rec["mslk"] = getattr(mslk, "__version__", "?")
    except Exception as ex:
        rec["mslk"] = f"none ({type(ex).__name__}: {str(ex)[:120]})"
    if not rec["mslk"].startswith("none") and q:
        try:
            with torch.no_grad():
                rec["kl_real_kernel_plain"] = kl(trained, m(input_ids=ids).logits.float().cpu())
        except Exception as ex:
            rec["kl_real_kernel_plain"] = f"{type(ex).__name__}: {str(ex)[:200]}"
        try:
            from torchao.quantization import Int4PreshuffledTensor
            for x in m.modules():
                w = getattr(x, "weight", None)
                if isinstance(w, Int4Tensor):
                    x.weight = torch.nn.Parameter(Int4PreshuffledTensor.from_int4_tensor(w), requires_grad=False)
            rec["repacked"] = "OK"
            with torch.no_grad():
                rec["kl_real_kernel_repacked"] = kl(trained, m(input_ids=ids).logits.float().cpu())
        except Exception as ex:
            rec["kl_real_kernel_repacked"] = f"{type(ex).__name__}: {str(ex)[:200]}"
    rec["cap"] = cap
    print("CHECK", json.dumps(rec), flush=True)


def compare_tf4(a, b):
    import unsloth, torch, glob
    def load(d):
        s = {}
        for f in sorted(glob.glob(d + "/*.bin")): s.update(torch.load(f, map_location="cpu", weights_only=False))
        return s
    A, B = load(a), load(b)
    same = A.keys() == B.keys()
    kinds, diff = {}, 0
    for k in A:
        x, y = A[k], B.get(k)
        kinds[type(x).__name__] = kinds.get(type(x).__name__, 0) + 1
        names = [n for n in ("qdata", "group_scale", "row_scale", "scale", "zero_point") if hasattr(x, n) and getattr(x, n) is not None]
        pairs = [(getattr(x, n), getattr(y, n)) for n in names] if names else [(x, y)]
        diff += any(not torch.equal(p, r) for p, r in pairs)
    print("TF4", json.dumps(dict(same_keys=same, kinds=kinds, tensors_differ=diff, n=len(A))), flush=True)


def driver(head):
    import torch
    print("GPU", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(), torch.__version__, sys.version.split()[0], flush=True)
    os.makedirs(ROOT, exist_ok=True)
    pip("--no-deps", "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo") or pip("--no-deps", "unsloth_zoo")
    minor = ".".join(torch.__version__.split(".")[:2]); cu = torch.__version__.split("+")[-1]
    ver = {"2.11": "1.1.1", "2.12": "1.2.0", "2.13": "1.3.0", "2.14": "1.4.0"}.get(minor)
    has_mslk = bool(ver) and pip("--no-deps", f"mslk=={ver}+{cu}", "--index-url", f"https://download.pytorch.org/whl/{cu}")
    r = sh([sys.executable, "-c", "import torch, mslk; print('MSLK loads', getattr(mslk,'__version__','?'))"]); print(r.stdout, r.stderr[-300:], flush=True)
    has_mslk = r.returncode == 0
    for arm, sha in (("base", BASE), ("head", head)):
        r = sh(f"git init -q {ROOT}/{arm} && cd {ROOT}/{arm} && git fetch -q --depth 1 {REPO} {sha} && git checkout -q FETCH_HEAD && git log -1 --format=%H")
        print(arm, r.stdout.strip(), r.stderr[-300:], flush=True)
    env = dict(os.environ, UNSLOTH_DISABLE_STATISTICS="1", TOKENIZERS_PARALLELISM="false")
    me = os.path.abspath(__file__)

    def run(what, arm, *args, extra=()):
        e = dict(env, PYTHONPATH=os.pathsep.join([*extra, f"{ROOT}/{arm}"]))
        r = subprocess.run([sys.executable, me, what, arm, *args], env=e, text=True, capture_output=True, cwd=ROOT, timeout=1200)
        lines = [l for l in r.stdout.splitlines() if re.match(r"(RESULT|CHECK|TF4) ", l)]
        print(*lines, sep="\n", flush=True)
        if not lines: print("NO RESULT", what, arm, args, "rc", r.returncode, (r.stdout[-1200:] + r.stderr[-2500:]), flush=True)
        return lines
    make_base(f"{ROOT}/tiny")
    ok = True
    for mode in ("noqat", "full_noqat"):
        run("--worker", "base", mode, f"{ROOT}/ctl_{mode}")
    for mode in ("lora", "full", "fullplain"):
        for arm in ("base", "head"):
            lines = run("--worker", arm, mode, f"{ROOT}/out_{arm}_{mode}")
            good = bool(lines) and '"export": "OK"' in lines[0]
            if good: ok &= bool(run("--check", arm, mode, f"{ROOT}/out_{arm}_{mode}"))
            if arm == "head": ok &= good
    if has_mslk:
        pip("--target", f"{ROOT}/tf4", "transformers==4.57.6", "huggingface_hub<1")
        for arm in ("base", "head"):
            run("--worker", arm, "full", f"{ROOT}/tf4_{arm}", extra=(f"{ROOT}/tf4",))
        run("--tf4", "head", f"{ROOT}/tf4_base", f"{ROOT}/tf4_head", extra=(f"{ROOT}/tf4",))
    print("DONE", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--worker": worker(*a[1:])
    elif a[0] == "--check": check(*a[1:])
    elif a[0] == "--tf4": compare_tf4(*a[2:])
    else: driver(a[0])
