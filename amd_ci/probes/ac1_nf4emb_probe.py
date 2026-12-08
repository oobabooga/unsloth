#!/usr/bin/env python3
"""Probe: opt-in NF4 frozen embeddings (unsloth/models/nf4_embedding.py) on a ROCm GPU. Observes only; JSON to --out.

Per state: a Gemma-like toy (16-bit vocab table, a frozen Gemma-style ScaledWordEmbedding per-layer table, a
trainable projection and head) runs forward + backward on the GPU in bfloat16. When this checkout carries
nf4_embedding.py (loaded by path), the per-layer table is converted with force = True and the same step is
compared with (a) a dense reference that uses the dequantized table (expected equal up to bf16 rounding) and
(b) the original bf16 table (NF4 error, recorded). Then a tiny random Gemma3n text model from transformers
(no download) is converted the same way, when transformers has it.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
obs: dict = {"state": a.state, "checks": {}, "metrics": {}, "info": {}, "compare_equal": {}}


def save():
    a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")


def check(name, ok, detail = "", head_required = False):
    obs["checks"][name] = {"ok": ok, "detail": str(detail)[:1500], "head_required": head_required}


def rel(x, y):
    return float((x.float() - y.float()).norm() / y.float().norm().clamp(min = 1e-12))


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    obs["gpu"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                  "available": torch.cuda.is_available(),
                  "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    import os as _os
    dev = _os.environ.get("AC1_DEV", "cuda")
    if dev == "cpu":
        torch.cuda.synchronize = lambda *a, **k: None

    class ToyScaledWordEmbedding(nn.Embedding):
        def __init__(self, n, d, scale):
            super().__init__(n, d)
            self.embed_scale = nn.Buffer(torch.tensor(scale), persistent = False)

        def forward(self, ids):
            return super().forward(ids) * self.embed_scale.to(self.weight.dtype)

    class Toy(nn.Module):
        def __init__(self, V = 8192, H = 256, L = 4):
            super().__init__()
            self.embed_tokens = nn.Embedding(V, H)
            self.per_layer = ToyScaledWordEmbedding(V, H * L, 16.0)
            self.proj = nn.Linear(H * L, H)
            self.lm_head = nn.Linear(H, V, bias = False)

        def get_input_embeddings(self):
            return self.embed_tokens

        def forward(self, ids):
            h = self.embed_tokens(ids) + self.proj(self.per_layer(ids))
            return self.lm_head(F.silu(h))

    def step(model, ids):
        model.zero_grad(set_to_none = True)
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), ids[:, 1:].flatten())
        loss.backward()
        torch.cuda.synchronize()
        return loss.detach().float(), logits.detach(), model.proj.weight.grad.detach().clone()

    torch.manual_seed(0)
    model = Toy().to(dev, torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)
    model.proj.weight.requires_grad_(True)
    ids = torch.randint(0, 8192, (2, 64), device = dev)
    loss0, logits0, grad0 = step(model, ids)
    check("toy bf16 forward/backward finite on GPU", bool(torch.isfinite(logits0).all() and torch.isfinite(grad0).all()),
          f"loss {float(loss0):.6f}")
    obs["compare_equal"]["toy_dense_loss"] = float(loss0)

    path = Path(a.checkout) / "unsloth" / "models" / "nf4_embedding.py"
    obs["info"]["nf4_module_present"] = path.is_file()
    if path.is_file():
        spec = importlib.util.spec_from_file_location("nf4_embedding", path)
        nf4 = importlib.util.module_from_spec(spec)
        sys.modules["nf4_embedding"] = nf4
        spec.loader.exec_module(nf4)
        # default off: nothing converted without the env var
        m_off = copy.deepcopy(model)
        saved_off = nf4.quantize_frozen_embeddings_nf4(m_off, verbose = False)
        check("default (env unset) converts nothing", saved_off == 0 and not nf4.is_nf4_embedding(m_off.per_layer),
              f"saved {saved_off}", head_required = True)
        nf4._MIN_BYTES = 64 * 1024
        qm = copy.deepcopy(model)
        before = torch.cuda.memory_allocated()
        saved = nf4.quantize_frozen_embeddings_nf4(qm, force = True, verbose = False)
        obs["info"]["bytes_saved"] = saved
        obs["info"]["converted"] = [n for n, m in qm.named_modules() if nf4.is_nf4_embedding(m)]
        check("per-layer table converted, vocab table kept 16-bit",
              nf4.is_nf4_embedding(qm.per_layer) and not nf4.is_nf4_embedding(qm.embed_tokens) and saved > 0,
              f"converted {obs['info']['converted']}, saved {saved} bytes", head_required = True)
        lq, logq, gq = step(qm, ids)
        # dense reference built from the dequantized table
        dm = copy.deepcopy(model)
        with torch.no_grad():
            dm.per_layer.weight.copy_(qm.per_layer.dequantize_weight() if hasattr(qm.per_layer, "dequantize_weight")
                                      else qm.per_layer.weight)
        ld, logd, gd = step(dm, ids)
        e_logits, e_grad, e_loss = rel(logq, logd), rel(gq, gd), abs(float(lq) - float(ld))
        obs["info"].update({"nf4_vs_dequant_dense": {"logits_rel": e_logits, "grad_rel": e_grad, "loss_abs": e_loss}})
        check("NF4 forward/backward == dense dequantized reference (rel <= 1e-2)",
              e_logits <= 1e-2 and e_grad <= 1e-2 and e_loss <= 1e-2,
              f"logits rel {e_logits:.3g}, proj grad rel {e_grad:.3g}, loss abs {e_loss:.3g}", head_required = True)
        o_logits, o_grad = rel(logq, logits0), rel(gq, grad0)
        obs["info"]["nf4_vs_original_bf16"] = {"logits_rel": o_logits, "grad_rel": o_grad,
                                               "loss_abs": abs(float(lq) - float(loss0))}
        check("NF4 vs original bf16 within NF4 error (rel <= 0.35)", o_logits <= 0.35 and o_grad <= 0.35,
              f"logits rel {o_logits:.3g}, grad rel {o_grad:.3g}", head_required = False)
        # dequantize restores plain
        try:
            nf4.dequantize_nf4_embeddings(qm)
            check("dequantize_nf4_embeddings restores a plain table", not nf4.is_nf4_embedding(qm.per_layer),
                  type(qm.per_layer).__name__, head_required = True)
        except Exception as e:  # noqa: BLE001
            check("dequantize_nf4_embeddings restores a plain table", False, f"{type(e).__name__}: {e}",
                  head_required = True)

        # tiny Gemma3n text model, random weights, no download
        try:
            from transformers import Gemma3nTextConfig, Gemma3nForCausalLM
            import transformers
            obs["info"]["transformers"] = transformers.__version__
            cfg = Gemma3nTextConfig(vocab_size = 4096, vocab_size_per_layer_input = 4096, hidden_size = 128,
                                    hidden_size_per_layer_input = 64, intermediate_size = 256,
                                    num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1,
                                    head_dim = 64, laurel_rank = 8, activation_sparsity_pattern = [0.0, 0.0],
                                    layer_types = ["sliding_attention", "full_attention"], sliding_window = 32,
                                    num_kv_shared_layers = 0, altup_num_inputs = 4)
            torch.manual_seed(0)
            g = Gemma3nForCausalLM(cfg).to(dev, torch.bfloat16).eval()
            for p in g.parameters():
                p.requires_grad_(False)
            tgt = g.model.layers[0].self_attn.q_proj.weight
            tgt.requires_grad_(True)
            gids = torch.randint(0, 4096, (1, 48), device = dev)

            def gstep(mm, param):
                mm.zero_grad(set_to_none = True)
                out = mm(input_ids = gids, labels = gids)
                out.loss.backward()
                torch.cuda.synchronize()
                return float(out.loss), out.logits.detach(), param.grad.detach().clone()

            gq_m = copy.deepcopy(g)
            gsaved = nf4.quantize_frozen_embeddings_nf4(gq_m, force = True, verbose = False)
            conv = [n for n, m in gq_m.named_modules() if nf4.is_nf4_embedding(m)]
            obs["info"]["gemma3n_converted"] = conv
            gd_m = copy.deepcopy(g)
            for n, m in gq_m.named_modules():
                if nf4.is_nf4_embedding(m):
                    with torch.no_grad():
                        gd_m.get_submodule(n).weight.copy_(m.dequantize_weight())
            l1, lg1, g1 = gstep(gq_m, gq_m.model.layers[0].self_attn.q_proj.weight)
            l2, lg2, g2 = gstep(gd_m, gd_m.model.layers[0].self_attn.q_proj.weight)
            l0, lg0, g0 = gstep(g, tgt)
            obs["info"]["gemma3n"] = {"saved": gsaved, "loss_nf4": l1, "loss_dequant_dense": l2, "loss_bf16": l0,
                                      "logits_rel_vs_dense": rel(lg1, lg2), "grad_rel_vs_dense": rel(g1, g2),
                                      "logits_rel_vs_bf16": rel(lg1, lg0)}
            check("tiny Gemma3n: per-layer table converted, fwd/bwd == dense dequantized (rel <= 2e-2)",
                  bool(conv) and rel(lg1, lg2) <= 2e-2 and rel(g1, g2) <= 2e-2 and abs(l1 - l2) <= 2e-2,
                  json.dumps(obs["info"]["gemma3n"]), head_required = True)
        except ImportError as e:
            obs["info"]["gemma3n_skipped"] = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001
            check("tiny Gemma3n: per-layer table converted, fwd/bwd == dense dequantized (rel <= 2e-2)", None,
                  f"harness could not build/run the tiny model: {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}")
except Exception as e:  # noqa: BLE001
    obs["fatal"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
save()
