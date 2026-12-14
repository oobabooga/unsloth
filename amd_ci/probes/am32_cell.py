#!/usr/bin/env python3
"""One AM32 cell (observes only, JSON to --out). Merged GPU-path PRs on ROCm, base vs head.

Generic result layout read by criteria/am32_regress.py:
  shas   {name: sha}    must be bitwise equal base vs head (regression evidence)
  nums   {name: float}  must agree within NUM_RTOL base vs head
  losses {step: float}  as nums (training flows)
  fix    {...}          where the PR is meant to change behaviour (reported, not judged against the base)
  head_checks {name: bool}  the PR's claim on this GPU (judged at head only)
  engage {...}, engaged_ok bool: the changed path ran
  step_s_med, peak_alloc_mib

Items:
  autofit  unsloth #23471: tiny Llama full finetune on the GPU with the in-backward optimizer (estimate / lagged /
           exact clip, max_grad_norm 1.0): losses, weight sha, step time; plus the PR's overflow case (a 1e20 grad
           then a clean step) on GPU float32 params: weights finite, coefficients vs the fp64 oracle.
  muon8    unsloth #23440: UnslothMuon momentum_8bit on GPU params (fp32 + bf16): uninterrupted 6 steps, torch
           state_dict resume after 3 (bitwise vs uninterrupted), portable_load_optimizer 8-bit / float receivers.
  qat      unsloth #23456: PEFT LoRA block on the GPU with merged QAT-LoRA (int4, int8-int4): 6 AdamW steps
           (losses, LoRA sha), then unload() and merge_and_unload() outputs vs base-only Q(W) / trained.
  gguf     unsloth #23472: tiny packed GGUF Qwen3 MoE (Q8_0 experts) moved to the GPU, expert LoRA, 3 SGD steps,
           merge_adapter + merged_16bit export vs base + delta, merge_and_unload leftovers.
  rloo     unsloth #23453: Qwen3-0.6B LoRA RLOO 3 steps (no vLLM, mask_truncated_completions on).
  grpo_ent unsloth-zoo #3740: Qwen3-0.6B LoRA GRPO 3 steps with an entropy bonus (fused route) and without.
  glm5     unsloth-zoo #3733: tiny GLM-5.3-Flash text model (the PR's test config) on the GPU, transformers 5.26+:
           patch install, indexer selections vs upstream on GPU, full forward hidden states.
"""
from __future__ import annotations

import argparse, contextlib, copy, hashlib, importlib.util, io, json, math, os, random, statistics, sys, time, traceback
from pathlib import Path

WORDS = ("the of and to in is was for on as with by he at from his an were are which this be or has had not but "
         "first one their its new after who they have two also been other more all she time year can city state "
         "river music school family war world house water light number system people group under began").split()

ap = argparse.ArgumentParser()
ap.add_argument("--item", required = True)
ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
ap.add_argument("--steps", type = int, default = 8)
ap.add_argument("--work", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--device", default = "cuda")
a = ap.parse_args()
DEV = a.device
res: dict = {"stage": "start", "item": a.item, "shas": {}, "nums": {}, "fix": {}, "head_checks": {}, "engage": {},
             "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}
HERE = Path(__file__).resolve().parent


def dump():
    a.out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")


def sha_tensors(named):
    h = hashlib.sha256()
    for n, t in named:
        h.update(str(n).encode())
        h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def sub(name, fn):
    """Run one sub-flow; an exception is recorded under errors[name], the rest continues."""
    try:
        fn()
    except BaseException as e:  # noqa: BLE001
        res.setdefault("errors", {})[name] = f"{type(e).__name__}: {str(e)[:600]}"
        res.setdefault("tracebacks", {})[name] = traceback.format_exc()[-2500:]
    dump()


log = io.StringIO()
times: dict = {}
try:
    if a.item in ("glm5", "grpo_ent"):
        os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    if a.item in ("glm5",):
        import torch  # zoo-only flow: unsloth itself is not needed
    else:
        import unsloth  # noqa: F401
        import torch
        res["unsloth_file"] = unsloth.__file__
    import transformers
    try:
        import unsloth_zoo
        res["unsloth_zoo_file"] = unsloth_zoo.__file__
        zv = unsloth_zoo.__version__
    except Exception as e:  # noqa: BLE001
        zv = f"ERR {e!r}"[:200]
    v = {"torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__, "unsloth_zoo": zv}
    for n in ("trl", "peft", "torchao", "gguf"):
        try:
            v[n] = __import__(n).__version__
        except Exception as e:  # noqa: BLE001
            v[n] = f"ERR {e!r}"[:160]
    if DEV == "cuda":
        v["device"] = torch.cuda.get_device_name(0)
        v["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        torch.cuda.reset_peak_memory_stats()
    res["versions"] = v
    res["stage"] = "imported"
    dump()

    def make_timer():
        from transformers import TrainerCallback
        marks = {}

        class Timer(TrainerCallback):
            def on_step_begin(self, args, state, control, **kw):
                sync()
                marks["t"] = time.perf_counter()

            def on_step_end(self, args, state, control, **kw):
                sync()
                if "t" in marks:
                    times.setdefault(a.item, {})[int(state.global_step)] = time.perf_counter() - marks.pop("t")
        return Timer()

    # ------------------------------------------------------------------ autofit (#23471)
    if a.item == "autofit":
        import unsloth.optimizers.auto_fit as af
        import unsloth.optimizers.bf16_stochastic_rounding as sr
        res["engage"]["clip_fix_present"] = "isfinite(prev_total)" in Path(af.__file__).read_text(encoding = "utf-8")

        def tiny():
            from transformers import LlamaConfig, LlamaForCausalLM
            cfg = LlamaConfig(vocab_size = 512, hidden_size = 256, intermediate_size = 512, num_hidden_layers = 4,
                              num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128,
                              tie_word_embeddings = True)
            torch.manual_seed(0)
            m = LlamaForCausalLM(cfg).to(torch.bfloat16).to(DEV)
            m._unsloth_full_finetuning = True
            return m

        def dataset():
            from datasets import Dataset
            g = torch.Generator().manual_seed(1)
            rows = []
            for _ in range(64):
                ids = torch.randint(0, 512, (64,), generator = g).tolist()
                rows.append({"input_ids": ids, "labels": list(ids)})
            return Dataset.from_list(rows)

        def train(clip_mode):
            from transformers import Trainer, TrainingArguments
            os.environ["UNSLOTH_AUTO_FIT_OPTIMIZER"] = "in_backward"
            os.environ["UNSLOTH_AUTO_FIT_CLIP"] = clip_mode

            class T(Trainer):
                pass
            sr.patch_trainer_bf16_stochastic_rounding(T)
            args = TrainingArguments(output_dir = str(a.work / f"af_{clip_mode}"), per_device_train_batch_size = 4,
                                     max_steps = a.steps, learning_rate = 1e-3, optim = "adamw_torch", max_grad_norm = 1.0,
                                     lr_scheduler_type = "cosine", warmup_steps = 1, report_to = [], logging_steps = 1,
                                     save_strategy = "no", seed = 0, dataloader_num_workers = 0, disable_tqdm = True,
                                     use_cpu = DEV == "cpu")
            model = tiny()
            tr = T(model = model, args = args, train_dataset = dataset(), callbacks = [make_timer()])
            af.install_auto_fit_optimizer(tr)
            with contextlib.redirect_stdout(log):
                tr.train()
            res["engage"][f"in_backward_{clip_mode}"] = bool(af.updates_in_backward(tr))
            res["engage"][f"opt_{clip_mode}"] = type(getattr(tr, "optimizer", None)).__name__
            ls = {int(h["step"]): float(h["loss"]) for h in tr.state.log_history if "loss" in h}
            gn = {int(h["step"]): float(h["grad_norm"]) for h in tr.state.log_history if "grad_norm" in h}
            for s, x in ls.items():
                res["nums"][f"{clip_mode}_loss_{s}"] = x
            for s, x in gn.items():
                res["nums"][f"{clip_mode}_gnorm_{s}"] = x
            res["shas"][f"{clip_mode}_weights"] = sha_tensors(sorted(model.state_dict().items()))
            res["nums"][f"{clip_mode}_finite"] = float(all(math.isfinite(x) for x in ls.values()))
        for mode in ("estimate", "lagged", "exact"):
            sub(f"train_{mode}", lambda mode = mode: train(mode))
        res["step_s"] = {k: v for k, v in times.get("autofit", {}).items()}

        def overflow():
            # The PR's test case on the GPU: step 1 has a 1e20 gradient (float32 squares overflow), step 2 is clean.
            g = torch.Generator().manual_seed(0)
            shapes = [(5, 3), (7,), (4, 4), (2,), (6, 2), (3,)]
            steps = []
            for k in range(2):
                grads = [torch.randn(s, generator = g, dtype = torch.float64) * (1 + i) for i, s in enumerate(shapes)]
                order = list(range(len(shapes)))[::-1] if k % 2 else list(range(len(shapes)))
                steps.append((grads, [order[:2], order[2:3], order[3:]]))
            steps[0][0][0] = steps[0][0][0] * 1e20
            for mode in ("estimate", "exact", "lagged"):
                params = [torch.nn.Parameter(torch.zeros(s, device = DEV)) for s in shapes]
                w = af.InBackwardOptimizer(torch.optim.SGD(params, lr = 1.0), max_grad_norm = 1.0, clip = mode,
                                           batch_bytes = 1 << 30)
                coefs = []
                for grads, batches in steps:
                    gd = [x.float().to(DEV) for x in grads]
                    before = [p.detach().clone() for p in params]
                    with w.armed():
                        for b in batches:
                            sum((params[i] * gd[i]).sum() for i in b).backward()
                    w.step()
                    coefs.append([((before[i] - params[i].detach()) / gd[i]).mean().item() for i in range(len(params))])
                sq = [float((x.double() ** 2).sum()) for x in steps[1][0]]
                want, seen = [None] * len(sq), 0.0
                for b in steps[1][1]:
                    seen += sum(sq[i] for i in b)
                    for i in b:
                        want[i] = min(1.0, 1.0 / (seen ** 0.5 + 1e-6))
                finite = all(bool(torch.isfinite(p).all()) for p in params)
                err = max((abs(x - y) / y for x, y in zip(coefs[1], want)), default = None) if all(map(math.isfinite, coefs[1])) else None
                res["fix"][f"overflow_{mode}"] = {"finite": finite, "rel_err_vs_oracle": err, "coef_step2": coefs[1][:3]}
                res["head_checks"][f"overflow_{mode}_finite_and_matches_oracle"] = bool(finite and err is not None and err < 1e-4)
        sub("overflow", overflow)
        res["engaged_ok"] = all(res["engage"].get(f"in_backward_{m}") for m in ("estimate", "lagged", "exact"))

    # ------------------------------------------------------------------ muon8 (#23440)
    elif a.item == "muon8":
        os.environ["UNSLOTH_MUON_8BIT_MIN_NUMEL"] = "0"
        import unsloth.optimizers.muon as muon
        from unsloth.optimizers.muon_8bit import q8_dequantize
        from unsloth.models import portable_resume as portable
        shapes = {"a": (4, 512), "b": (24, 300), "c": (3, 8, 70), "d": (256, 1024)}

        class M(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                g = torch.Generator().manual_seed(0)
                for n, s in shapes.items():
                    setattr(self, n, torch.nn.Parameter((torch.randn(s, generator = g) * 0.1).to(dtype).to(DEV)))

        def opt(m, eight):
            return muon.UnslothMuon([{"params": list(m.parameters()), "use_muon": True}], lr = 0.02, weight_decay = 0.1,
                                    momentum_8bit = eight)

        def step(m, o, seed):
            g = torch.Generator().manual_seed(100 + seed)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator = g).to(p.dtype).to(DEV)
            o.step()

        def flows(dtype):
            tag = str(dtype).split(".")[-1]
            m = M(dtype)
            o = opt(m, True)
            sync(); t0 = time.perf_counter()
            for s in range(6):
                step(m, o, s)
            sync()
            times.setdefault("muon8", {})[f"{tag}"] = (time.perf_counter() - t0) / 6
            res["shas"][f"{tag}_uninterrupted"] = sha_tensors(sorted(m.named_parameters()))
            res["engage"][f"{tag}_8bit_state"] = all("momentum_q" in o.state[p] for p in m.parameters())
            # torch state_dict resume after 3 steps
            m2 = M(dtype); o2 = opt(m2, True)
            for s in range(3):
                step(m2, o2, s)
            sd = copy.deepcopy(o2.state_dict())
            m3 = M(dtype); m3.load_state_dict(m2.state_dict()); o3 = opt(m3, True)
            o3.load_state_dict(sd)
            for s in range(3, 6):
                step(m3, o3, s)
            res["shas"][f"{tag}_resumed"] = sha_tensors(sorted(m3.named_parameters()))
            res["head_checks"][f"{tag}_resume_bitwise_uninterrupted"] = res["shas"][f"{tag}_resumed"] == res["shas"][f"{tag}_uninterrupted"]
            # portable resume by name (the PR): 8-bit and float receivers
            for eight in (True, False):
                k = f"{tag}_portable_{'8bit' if eight else 'float'}"
                try:
                    m4 = M(dtype); m4.load_state_dict(m2.state_dict()); o4 = opt(m4, eight)
                    portable.portable_load_optimizer(m4, o4, copy.deepcopy(sd))
                    dec = [torch.equal(o4.state[q]["momentum_buffer"].float(),
                                       q8_dequantize(o2.state[p]["momentum_q"], o2.state[p]["momentum_absmax"], torch.float32))
                           for p, q in zip(m2.parameters(), m4.parameters()) if "momentum_buffer" in o4.state[q]]
                    diag = {}
                    if eight:
                        # one step on both, then compare codes / scales / weights (where a repack diverges)
                        m5 = copy.deepcopy(m2); o5 = opt(m5, True); o5.load_state_dict(copy.deepcopy(sd))
                        step(m4, o4, 3); step(m5, o5, 3)
                        pq = [(o4.state[q], o5.state[p]) for p, q in zip(m5.parameters(), m4.parameters())]
                        diag = {"codes_equal": [bool(torch.equal(x.get("momentum_q"), y.get("momentum_q"))) if torch.is_tensor(x.get("momentum_q")) else None for x, y in pq],
                                "absmax_equal": [bool(torch.equal(x.get("momentum_absmax"), y.get("momentum_absmax"))) if torch.is_tensor(x.get("momentum_absmax")) else None for x, y in pq],
                                "absmax_shape": [[list(x["momentum_absmax"].shape), list(y["momentum_absmax"].shape)] if torch.is_tensor(x.get("momentum_absmax")) else None for x, y in pq],
                                "code_mismatch": [int((x["momentum_q"] != y["momentum_q"]).sum()) if torch.is_tensor(x.get("momentum_q")) else None for x, y in pq],
                                "weight_maxdiff": [float((p - q).abs().max()) for p, q in zip(m5.parameters(), m4.parameters())],
                                "keys": [sorted(x) for x, _ in pq][:1]}
                        rng_steps = range(4, 6)
                    else:
                        rng_steps = range(3, 6)
                    for s in rng_steps:
                        step(m4, o4, s)
                    res["fix"][k + "_diag"] = diag
                    res["fix"][k] = {"ok": True, "decoded_exact": all(dec) and len(dec) == len(shapes),
                                     "sha": sha_tensors(sorted(m4.named_parameters())),
                                     "equals_uninterrupted": sha_tensors(sorted(m4.named_parameters())) == res["shas"][f"{tag}_uninterrupted"]}
                    res["head_checks"][k + "_loads"] = True
                    if eight:
                        res["head_checks"][k + "_equals_uninterrupted"] = res["fix"][k]["equals_uninterrupted"]
                except Exception as e:  # noqa: BLE001
                    res["fix"][k] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
                    res["head_checks"][k + "_loads"] = False
        for dt in (torch.float32, torch.bfloat16):
            sub(f"muon_{dt}", lambda dt = dt: flows(dt))
        res["step_s"] = times.get("muon8", {})
        res["engaged_ok"] = bool(res["engage"].get("float32_8bit_state")) and bool(res["engage"].get("bfloat16_8bit_state"))

    # ------------------------------------------------------------------ qat (#23456)
    elif a.item == "qat":
        import peft
        import torch.nn.functional as F
        from unsloth.models import _qat_lora_merged as qlm
        from unsloth.models._utils import _prepare_model_for_qat
        os.environ["UNSLOTH_QAT_WEIGHT_MEMO"] = "0"
        DIM = 256
        res["engage"]["unload_patch_present"] = hasattr(qlm, "_patch_peft_unload")

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
                self.up_proj = torch.nn.Linear(DIM, 2 * DIM, bias = False)
                self.down_proj = torch.nn.Linear(2 * DIM, DIM, bias = False)

            def forward(self, x):
                return self.down_proj(torch.relu(self.up_proj(x)))

        def scheme_of(s):
            if s != "int8-int4":
                return s
            from torchao.quantization import Int8DynamicActivationIntxWeightConfig
            from torchao.quantization.granularity import PerGroup
            from unsloth.models._utils import TorchAOConfig
            cfg = Int8DynamicActivationIntxWeightConfig(weight_dtype = torch.int4, weight_granularity = PerGroup(32))
            only_base = lambda m, fqn: isinstance(m, torch.nn.Linear) and fqn.endswith("base_layer")
            return TorchAOConfig(qat_scheme = None, base_config_and_filter_fns = [(cfg, only_base)])

        def build(s):
            torch.manual_seed(0)
            m = peft.get_peft_model(Block().to(DEV), peft.LoraConfig(r = 8, lora_alpha = 16, target_modules = ["up_proj", "down_proj"],
                                                                     lora_dropout = 0.0))
            for n, p in m.named_parameters():
                if "lora_B" in n:
                    torch.nn.init.normal_(p, std = 0.02)
            return _prepare_model_for_qat(m, scheme_of(s), lora_mode = "merged")

        def trained(s):
            m = build(s)
            o = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr = 1e-3)
            g = torch.Generator().manual_seed(1)
            x = torch.randn(64, DIM, generator = g).to(DEV)
            y = torch.randn(64, DIM, generator = g).to(DEV)
            losses = []
            sync(); t0 = time.perf_counter()
            for _ in range(6):
                loss = F.mse_loss(m(x), y)
                loss.backward(); o.step(); o.zero_grad(set_to_none = True)
                losses.append(float(loss))
            sync()
            return m, x, losses, (time.perf_counter() - t0) / 6

        def flow(s):
            qlm_stats = None
            m, x, losses, dt = trained(s)
            qlm_stats = dict(getattr(qlm, "_STATS", {}))
            res["engage"][f"{s}_layers"] = qlm_stats.get("layers")
            times.setdefault("qat", {})[s] = dt
            for i, l in enumerate(losses):
                res["nums"][f"{s}_loss_{i}"] = l
            res["shas"][f"{s}_lora"] = sha_tensors(sorted((n, p) for n, p in m.named_parameters() if "lora_" in n))
            with torch.no_grad():
                out_trained = m(x)
                with m.disable_adapter():
                    out_base = m(x)
            res["shas"][f"{s}_out_trained"] = sha_tensors([("o", out_trained)])
            res["shas"][f"{s}_out_base_only"] = sha_tensors([("o", out_base)])
            m_u, _, _, _ = trained(s)
            plain = m_u.unload()
            with torch.no_grad():
                out_unload = plain(x)
            d_base = (out_unload - out_base).abs().max().item()
            d_trained = (out_unload - out_trained).abs().max().item()
            res["fix"][f"{s}_unload"] = {"max_diff_vs_base_only": d_base, "max_diff_vs_trained": d_trained,
                                         "quantizers": sorted({type(mm._modules.get("weight_fake_quantizer")).__name__
                                                               for mm in plain.modules() if mm._modules.get("weight_fake_quantizer") is not None})}
            res["head_checks"][f"{s}_unload_is_base_only"] = d_base < 1e-5
            m_m, _, _, _ = trained(s)
            merged = m_m.merge_and_unload()
            with torch.no_grad():
                out_merged = merged(x)
            d = (out_merged - out_trained).abs().max().item()
            res["fix"][f"{s}_merge_and_unload"] = {"max_diff_vs_trained": d}
            res["head_checks"][f"{s}_merge_and_unload_close_to_trained"] = d < 5e-2 * max(1e-6, out_trained.abs().max().item())
            # The plain model trains afterwards (no stale merged state)
            for p in merged.parameters():
                p.requires_grad_(True)
            loss = F.mse_loss(merged(x), torch.zeros_like(out_trained))
            loss.backward()
            res["head_checks"][f"{s}_merged_backward_finite"] = all(p.grad is None or bool(torch.isfinite(p.grad).all())
                                                                    for p in merged.parameters())
        for s in ("int4", "int8-int4"):
            sub(f"qat_{s}", lambda s = s: flow(s))
        res["step_s"] = times.get("qat", {})
        res["engaged_ok"] = bool(res["engage"].get("int4_layers"))

    # ------------------------------------------------------------------ gguf (#23472)
    elif a.item == "gguf":
        import peft
        from unsloth.models import gguf_packed as gp
        spec = importlib.util.spec_from_file_location("am32_gguf_helpers", HERE / "am32_tests" / "test_gguf_packed_expert_merge_export.py")
        H = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(H)
        res["engage"]["supported"] = gp.gguf_packed_supported()
        res["engage"]["unload_patch_present"] = hasattr(gp, "_merge_densified_expert_params")
        EXP = "model.layers.0.mlp.experts"

        def flow():
            tmp = a.work / "gguf"
            tmp.mkdir(exist_ok = True)
            model = H._load_packed(tmp)
            model.to(DEV)
            experts = model.get_submodule(EXP)
            res["engage"]["packed_after_to"] = [getattr(getattr(experts, n), "packed_format", None) for n in ("gate_up_proj", "down_proj")]
            res["engage"]["expert_device"] = str(getattr(experts, "gate_up_proj").device)
            bases = {n: getattr(experts, n).dequantize(dtype = torch.float32) for n in ("gate_up_proj", "down_proj")}
            res["shas"]["dequant_bases"] = sha_tensors(sorted(bases.items()))
            lora = peft.get_peft_model(model, peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = [],
                                                               target_parameters = ["experts.gate_up_proj", "experts.down_proj"]))
            torch.manual_seed(1)
            with torch.no_grad():
                for n, p in lora.named_parameters():
                    if "lora_" in n:
                        p.normal_(0, 0.1)
            o = torch.optim.SGD([p for p in lora.parameters() if p.requires_grad], lr = 1e-2)
            g = torch.Generator().manual_seed(2)
            ids = torch.randint(0, 128, (2, 32), generator = g).to(DEV)
            sync(); t0 = time.perf_counter()
            for i in range(3):
                loss = lora(input_ids = ids, labels = ids).loss
                loss.backward(); o.step(); o.zero_grad(set_to_none = True)
                res["nums"][f"loss_{i}"] = float(loss)
            sync()
            times.setdefault("gguf", {})["train"] = (time.perf_counter() - t0) / 3
            with torch.no_grad():
                logits_lora = lora(input_ids = ids).logits.float()
            res["shas"]["logits_lora"] = sha_tensors([("l", logits_lora)])
            lora.merge_adapter()
            live = lora.get_base_model().get_submodule(EXP)
            while hasattr(live, "base_layer"):
                live = live.base_layer
            want = {n: getattr(live, n).detach().float().clone() for n in bases}
            with torch.no_grad():
                logits_merged = lora(input_ids = ids).logits.float()
            res["nums"]["merged_vs_lora_logits_maxdiff"] = (logits_merged - logits_lora).abs().max().item()
            res["fix"]["is_packed_after_merge_adapter"] = gp.is_gguf_packed_model(lora)
            from safetensors.torch import load_file
            from unsloth.save import unsloth_generic_save
            out = tmp / "out"
            try:
                unsloth_generic_save(lora, None, str(out), save_method = "merged_16bit", dtype = torch.float32)
                saved = {}
                for f in out.glob("*.safetensors"):
                    saved.update(load_file(str(f)))
                errs = {}
                for n in bases:
                    key = f"{EXP}.{n}"
                    errs[n] = (saved[key].float() - want[n].cpu()).abs().max().item() if key in saved else None
                res["fix"]["export_err_vs_base_plus_delta"] = errs
                res["head_checks"]["export_adds_delta_once"] = all(e is not None and e < 1e-3 for e in errs.values())
            except Exception as e:  # noqa: BLE001
                res["fix"]["export_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                res["head_checks"]["export_adds_delta_once"] = False
            lora.unmerge_adapter()
            with torch.no_grad():
                logits_unmerged = lora(input_ids = ids).logits.float()
            res["nums"]["unmerged_vs_lora_logits_maxdiff"] = (logits_unmerged - logits_lora).abs().max().item()
            plain = lora.merge_and_unload()
            left = sum(1 for m in plain.modules() if getattr(gp, "_GGUF_PACKED_STATE", "_x") in m.__dict__)
            with torch.no_grad():
                logits_plain = plain(input_ids = ids).logits.float()
            res["fix"]["after_merge_and_unload"] = {"kept_gguf_blocks": left,
                                                    "plain_vs_lora_maxdiff": (logits_plain - logits_lora).abs().max().item()}
            res["head_checks"]["unload_drops_kept_blocks"] = left == 0
        sub("gguf", flow)
        res["step_s"] = times.get("gguf", {})
        res["engaged_ok"] = res["engage"].get("supported") is None and "cuda" in str(res["engage"].get("expert_device"))

    # ------------------------------------------------------------------ rloo (#23453) / grpo_ent (zoo #3740)
    elif a.item in ("rloo", "grpo_ent"):
        from unsloth import FastLanguageModel
        from datasets import Dataset

        def load():
            m, t = FastLanguageModel.from_pretrained(a.model, max_seq_length = 1024, load_in_4bit = False, dtype = torch.bfloat16)
            m = FastLanguageModel.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407,
                                                 target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                                                 use_gradient_checkpointing = "unsloth")
            return m, t
        rng = random.Random(0)
        ps = [" ".join(rng.choice(WORDS) for _ in range(rng.randint(40, 120))) + ". Continue the story:" for _ in range(32)]

        def reward(completions, **kw):
            return [-abs(len(c if isinstance(c, str) else str(c)) - 60) / 60.0 for c in completions]

        def run(tag, trainer_name, extra_cfg, entropy_coef = None):
            import trl
            model, tok = load()
            Cfg = getattr(trl, f"{trainer_name}Config")
            Tr = getattr(trl, f"{trainer_name}Trainer")
            fields = getattr(Cfg, "__dataclass_fields__", {})
            kw = dict(output_dir = str(a.work / f"out_{tag}"), per_device_train_batch_size = 4, num_generations = 4,
                      gradient_accumulation_steps = 1, max_completion_length = 24, max_steps = 3, beta = 0.0,
                      learning_rate = 5e-5, logging_steps = 1, seed = 3407, report_to = "none", bf16 = True,
                      save_strategy = "no", temperature = 1.0, **extra_cfg)
            if entropy_coef is not None and "entropy_coef" in fields:
                kw["entropy_coef"] = entropy_coef
            kw = {k: x for k, x in kw.items() if k in fields or k in ("output_dir",)}
            tr = Tr(model = model, processing_class = tok, reward_funcs = reward, train_dataset = Dataset.from_dict({"prompt": ps}),
                    args = Cfg(**kw), callbacks = [make_timer()])
            if entropy_coef is not None and "entropy_coef" not in fields:
                tr.entropy_coef = entropy_coef
            res["engage"][f"{tag}_entropy_coef_via"] = "config" if entropy_coef is not None and "entropy_coef" in fields else ("attr" if entropy_coef is not None else None)
            try:
                src = Path(sys.modules[type(tr).__module__].__file__).read_text(encoding = "utf-8")
                res["engage"][f"{tag}_trainer_has_unsloth_truncation"] = "_unsloth_grpo_is_truncated" in src
                res["engage"][f"{tag}_truncation_calls"] = src.count("_unsloth_grpo_is_truncated(") - src.count("def _unsloth_grpo_is_truncated(")
                res["engage"][f"{tag}_trainer_file"] = sys.modules[type(tr).__module__].__file__
            except Exception as e:  # noqa: BLE001
                res["engage"][f"{tag}_src_err"] = repr(e)[:200]
            stats0 = None
            try:
                from unsloth_zoo.rl_replacements import GRPO_FUSED_ROUTE_STATS as FS
                stats0 = dict(FS)
            except Exception:  # noqa: BLE001
                FS = None
            sync()
            with contextlib.redirect_stdout(log):
                tr.train()
            hist = tr.state.log_history
            for h in hist:
                if "loss" in h:
                    s = int(h["step"])
                    res["nums"][f"{tag}_loss_{s}"] = float(h["loss"])
                    for k in ("reward", "completions/clipped_ratio", "grad_norm"):
                        if k in h:
                            res["nums"][f"{tag}_{k}_{s}"] = float(h[k])
                    if "entropy" in h:
                        res["fix"][f"{tag}_entropy_{s}"] = float(h["entropy"])
            res["engage"][f"{tag}_log_keys"] = sorted({k for h in hist for k in h})[:60]
            if FS is not None:
                res["engage"][f"{tag}_fused_route"] = {k: FS[k] - (stats0 or {}).get(k, 0) for k in FS}
            res["shas"][f"{tag}_lora"] = sha_tensors(sorted((n, p) for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n))
            res["step_s"] = dict(times.get(a.item, {}))
            times.pop(a.item, None)
            ents = [x for k, x in res["fix"].items() if k.startswith(f"{tag}_entropy_")]
            res["fix"][f"{tag}_entropy_logged"] = bool(ents) and all(math.isfinite(x) and x != 0.0 for x in ents)
            del tr, model
            if DEV == "cuda":
                torch.cuda.empty_cache()
        if a.item == "rloo":
            sub("rloo", lambda: run("rloo", "RLOO", {"mask_truncated_completions": True}))
            sub("rloo_nomask", lambda: run("rloo_nomask", "RLOO", {"mask_truncated_completions": False}))
            res["engaged_ok"] = (res["engage"].get("rloo_truncation_calls") or 0) > 0
        else:
            sub("grpo_ent", lambda: run("grpo_ent", "GRPO", {}, entropy_coef = 0.01))
            res["head_checks"]["grpo_ent_entropy_metric_logged"] = bool(res["fix"].get("grpo_ent_entropy_logged"))
            ent_steps = res.get("step_s")
            sub("grpo_plain", lambda: run("grpo_plain", "GRPO", {}))
            res["step_s_ent"] = ent_steps
            res["engaged_ok"] = (res["engage"].get("grpo_ent_fused_route") or {}).get("fused", 0) > 0

    # ------------------------------------------------------------------ glm5 (zoo #3733)
    elif a.item == "glm5":
        import unsloth_zoo  # noqa: F401
        from unsloth_zoo.temporary_patches import glm5_next_sparse_flex as g
        from unsloth_zoo.flex_attention import sparse as gates
        from transformers.models.glm5_next import modeling_glm5_next as m
        from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
        TOPK, KPOOL = 64, 16
        ref_attn, ref_idx = m.Glm5NextTextAttention.forward, m.Glm5NextTextIndexer.forward
        g.patch_glm5_next_sparse()
        res["engage"]["installed"] = "indexer" in g._REFERENCE
        res["engage"]["layout"] = g._MODELING.get("layout") if hasattr(g, "_MODELING") else None
        res["fix"]["patch_installed"] = res["engage"]["installed"]
        res["head_checks"]["patch_installs_on_this_transformers"] = res["engage"]["installed"]

        def cfg():
            c = Glm5NextTextConfig(hidden_size = 64, intermediate_size = 64, moe_intermediate_size = 32, num_hidden_layers = 4,
                                   num_attention_heads = 4, num_key_value_heads = 4, qk_nope_head_dim = 16, qk_rope_head_dim = 0,
                                   v_head_dim = 16, kv_lora_rank = 32, q_lora_rank = 32, vocab_size = 256, index_topk = TOPK,
                                   index_n_heads = 4, index_head_dim = 16, index_kpool = KPOOL, n_routed_experts = 4,
                                   num_experts_per_tok = 2, linear_num_heads = 2, linear_head_dim = 16, pad_token_id = 0,
                                   layer_types = ["indexed_attention", "indexed_attention", "linear_attention", "indexed_attention"],
                                   indexer_types = ["full", "shared", "full", "full"],
                                   mlp_layer_types = ["dense", "dense", "sparse", "dense"])
            c._attn_implementation = "sdpa"
            return c

        def selected(ti, kv):
            valid = (ti >= 0) & (ti < kv)
            out = torch.zeros(*ti.shape[:2], kv + 1, dtype = torch.bool, device = ti.device)
            out.scatter_(-1, torch.where(valid, ti, kv).long(), True)
            return out[..., :kv]

        def indexer():
            c = cfg()
            torch.manual_seed(0)
            idx = m.Glm5NextTextIndexer(c, 0).to(DEV)
            with torch.no_grad():
                for p in idx.parameters():
                    p.normal_(0, 0.5)
            compressed = res["engage"]["layout"] == "compressed"
            agree, n = 0, 0
            for seq in (40, 95, 300):
                for layout in ("none", "left", "right"):
                    gg = torch.Generator().manual_seed(1)
                    hidden = torch.randn(2, seq, c.hidden_size, generator = gg).to(DEV)
                    q_res = torch.randn(2, seq, c.q_lora_rank, generator = gg).to(DEV)
                    mask = torch.ones(2, seq, dtype = torch.bool)
                    if layout == "left":
                        mask[0, :37] = False
                    elif layout == "right":
                        mask[-1, seq - 29:] = False
                    im = torch.nn.functional.pad(mask.long().cumsum(-1), (1, 0)) if compressed else mask
                    im = im.to(DEV)
                    ref = ref_idx(idx, hidden, q_res, im, None)
                    ours = m.Glm5NextTextIndexer.forward(idx, hidden, q_res, im, None)
                    res["shas"][f"idx_{seq}_{layout}"] = sha_tensors([("s", selected(ours, seq).to(torch.uint8))])
                    n += 1
                    agree += int(torch.equal(selected(ours, seq), selected(ref, seq)))
            res["nums"]["indexer_agree_upstream"] = agree / max(n, 1)
            res["head_checks"]["indexer_matches_upstream_on_gpu"] = agree == n
            res["engage"]["sparse_stats"] = {k: dict(v) for k, v in gates.SPARSE_ATTN_STATS.items()}
        sub("indexer", indexer)

        def model_forward():
            c = cfg()
            torch.manual_seed(0)
            model = m.Glm5NextTextModel(c).to(DEV).eval()
            gg = torch.Generator().manual_seed(3)
            ids = torch.randint(1, 256, (2, 300), generator = gg).to(DEV)
            am = torch.ones(2, 300, dtype = torch.long, device = DEV)
            am[1, 260:] = 0
            with torch.no_grad():
                out = model(input_ids = ids, attention_mask = am).last_hidden_state.float()
            res["nums"]["model_hidden_absmean"] = out[0].abs().mean().item()
            res["nums"]["model_hidden_row1_valid_absmean"] = out[1, :260].abs().mean().item()
            res["nums"]["model_hidden_finite"] = float(bool(torch.isfinite(out[:, :260]).all()))
            # Upstream forward on the same model (the head's patch swapped back) vs the installed path
            if res["engage"]["installed"]:
                cur_a, cur_i = m.Glm5NextTextAttention.forward, m.Glm5NextTextIndexer.forward
                m.Glm5NextTextAttention.forward, m.Glm5NextTextIndexer.forward = ref_attn, ref_idx
                try:
                    with torch.no_grad():
                        up = model(input_ids = ids, attention_mask = am).last_hidden_state.float()
                finally:
                    m.Glm5NextTextAttention.forward, m.Glm5NextTextIndexer.forward = cur_a, cur_i
                d = (out[:, :260] - up[:, :260]).abs().max().item() / max(up[:, :260].abs().max().item(), 1e-9)
                res["fix"]["patched_vs_upstream_rel"] = d
                res["head_checks"]["model_patched_matches_upstream"] = d < 1e-3
        sub("model", model_forward)
        res["engaged_ok"] = "indexer" in (res.get("errors") or {}) or bool(res["shas"])
    else:
        raise SystemExit(f"unknown item {a.item}")
    sync()
    if DEV == "cuda":
        res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    st = res.get("step_s") or {}
    timed = [x for k, x in sorted(st.items(), key = lambda kv: str(kv[0])) if not (isinstance(k, int) and k <= 1)]
    res["step_s_med"] = statistics.median(timed) if timed else None
    res["stage"] = "done"
except BaseException as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    res["traceback"] = traceback.format_exc()[-4000:]
res["log_tail"] = log.getvalue()[-1500:]
dump()
