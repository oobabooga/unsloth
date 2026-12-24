"""Same tokens and logits: all on the card / whole layers streamed / routed experts only. python tiny_check.py --src patch.tgz"""
import os, sys, subprocess, tarfile, json, pathlib, traceback
ONPATH = "--on-path" in sys.argv
tree = sys.argv[sys.argv.index("--tree") + 1] if "--tree" in sys.argv else ""; src = "" if tree or ONPATH else sys.argv[sys.argv.index("--src") + 1]
CORE, ZOO = "c6800de80625ee909d932829a075f39f8abda304", "f438e483406d4d5926af59d43916fa40bd9a2082"
d = os.path.abspath("src_patch")

def _meta(d):   # the packages' own import checks ask for installed metadata
    for name, pkg in (("unsloth", "unsloth"), ("unsloth_zoo", "unsloth_zoo")):
        i = f"{d}/{name}-2026.12.99.dist-info"; os.makedirs(i, exist_ok=True); open(i + "/METADATA", "w").write(f"Metadata-Version: 2.1\nName: {name}\nVersion: 2026.12.99\n")
if not tree and not ONPATH and not os.path.isdir(d):
    os.makedirs(d)
    for repo, sha in (("unsloth", CORE), ("unsloth-zoo", ZOO)):
        t = f"{d}/{repo}.tgz"; subprocess.run(["curl", "-sfL", "--retry", "5", "-o", t, f"https://codeload.github.com/unslothai/{repo}/tar.gz/{sha}"], check=True)
        subprocess.run(["tar", "-xzf", t, "-C", d, "--strip-components=1"], check=True); os.remove(t)
    tarfile.open(src).extractall(d, filter="data"); [subprocess.run(["patch", "-p1", "-d", d, "-i", f"{d}/{x}.diff"], check=True) for x in ("zoo", "core") if os.path.getsize(f"{d}/{x}.diff")]
if not ONPATH: sys.path[:0] = [tree + "/core", tree + "/zoo", os.path.dirname(os.path.abspath(__file__))] if tree else [d, d + "/tests"]
if not tree and not ONPATH: _meta(d)
import unsloth, unsloth_zoo, torch, transformers
print(unsloth.__file__, unsloth_zoo.__file__, torch.__version__, transformers.__version__, torch.cuda.get_device_name(0), flush=True)
from unsloth_zoo import block_swap as bs
try:
    from unsloth_zoo import offloaded_experts as oe; oe._MIN_STACK_BYTES = 0
except ImportError: oe = None   # the tree without the change: whole layers only
DT = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
EMB = [torch.float32]
out, bad = {}, 0
def check(name, fn):
    global bad
    try: out[name] = fn(); print("OK  ", name, out[name], flush=True)
    except Exception as e: bad += 1; out[name] = repr(e) + " | " + " | ".join(f"{f.filename[-60:]}:{f.lineno} {f.name}: {f.line}" for f in traceback.extract_tb(e.__traceback__)[-9:]); print("FAIL", name, flush=True); traceback.print_exc()
def layers_of(m): return bs.find_decoder_layers(m)
def logits(m, ids): 
    with torch.inference_mode(): return m(input_ids=ids, use_cache=False).logits.float()
def gen(m, ids, n=24):
    with torch.inference_mode(): return m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0)
def grad(m, x, always=False):
    m.train(); emb = m.get_input_embeddings()(x).detach().to(EMB[0]).requires_grad_()
    m(inputs_embeds=emb, use_cache=False).logits.float().square().mean().backward(); m.eval(); return emb.grad.detach().clone()
def gdiff(a, b):   # equal, share of finite values, largest difference relative to the largest value
    ok = a.isfinite() & b.isfinite(); a, b = a.float(), b.float()
    return dict(equal=bool(torch.equal(a, b)), same_nonfinite=bool(torch.equal(a.isfinite(), b.isfinite())), finite=round(float(ok.float().mean()), 4), rel=float((a - b)[ok].abs().max() / a[ok].abs().max().clamp(min=1e-30)) if ok.any() else None)
def run(m, vocab, slots_list=(0, 3, 10**6), disk=False):
    m.eval(); r = {}
    ids = torch.randint(1, vocab, (3, 9), generator=torch.Generator().manual_seed(0)).cuda()
    with torch.no_grad(): m(input_ids=ids)   # model.to() left the stacks' small companions behind: moved here, outside inference mode
    ref, tok = logits(m, ids), gen(m, ids)
    long = torch.randint(1, vocab, (3, 100), generator=torch.Generator().manual_seed(1)).cuda(); reflong, toklong = logits(m, long), gen(m, long, 6)
    layers = layers_of(m); n = len(layers) - 1 if len(layers) > 1 else 1
    if disk: os.environ["UNSLOTH_OFFLOAD_HOST_LIMIT"] = disk
    sw = bs.BlockSwap(layers, n, model=m); os.environ.pop("UNSLOTH_OFFLOAD_HOST_LIMIT", None); m._unsloth_block_swap = layers._unsloth_block_swap = sw   # as the loader does
    r["on_disk"] = sum(b.disk is not None for b in sw.blocks); assert bool(r["on_disk"]) == bool(disk)
    r["stream_diff"] = float((logits(m, ids) - ref).abs().max()); assert torch.equal(gen(m, ids), tok)
    x = ids.clone(); g0 = grad(m, x); aa = [gdiff(g0, grad(m, x)) for _ in range(3)]; r["grad_AA"] = aa; print("GRAD A/A", aa, flush=True)
    sure = all(q["equal"] for q in aa)
    for pageable in (False,) if disk else (False, True):
        for slots in slots_list if oe else ():
            sw.unlift()   # the generate before may have moved all layers of this tiny model to the card
            st = [oe.expert_stacks(b) for b in sw.blocks]; assert all(st), "no stacks found"
            per = sum(oe._spec(b, k)[2] // mod.num_experts for b, s in zip(sw.blocks, st) for mod, ks in s.items() for k in ks)
            need = sum(b.nbytes() for b in sw.blocks) + 10**6
            keep = oe.OffloadedExperts.__init__
            def init(self, blocks, room, stacks, keep=keep):
                class R(dict): pass
                keep(self, blocks, {k: max(v, 0) for k, v in room.items()}, stacks)
                if pageable:
                    for en in self.layers:
                        for e in en:
                            for q in e.source: q.pinned = False
            oe.OffloadedExperts.__init__ = init
            # room for exactly `slots` cached experts per layer
            home = sw.blocks[0].home
            rest = sum(oe._spec(b, k)[2] + 512 for b, s in zip(sw.blocks, st) for k in range(len(b.params)) if k not in {q for ks in s.values() for q in ks})
            whole = max(sum(-(-oe._spec(b, k)[2] // 256) * 256 for ks in s.values() for k in ks) for b, s in zip(sw.blocks, st))
            pool = sum(n for _, n in sw._pool_sizes())
            got = sw.lift_experts({home: rest + 2 * whole + min(slots, 64) * per - pool}); oe.OffloadedExperts.__init__ = keep; make = type(sw._experts).make_cache
            sw._experts.make_cache = lambda self=sw._experts: (setattr(self, 'spare', lambda d: min(slots, 64) * per), make(self))
            assert got == len(sw.blocks), got
            ex = sw._experts
            df = float((logits(m, ids) - ref).abs().max()); t = gen(m, ids); rep = ex.report()
            if sw._experts is None:   # declined: whole layers served it
                assert torch.equal(t, tok); r['declined'] = True; sw.__dict__.pop('_experts_declined', None); continue
            assert rep["forwards"] >= 20 * len(sw.blocks), ("generate went past the cache", rep); assert torch.equal(t, tok), ("tokens differ", slots, pageable, df)
            lg = float((logits(m, long) - reflong).abs().max()); assert ex.report()["whole"] > rep["whole"]; assert torch.equal(gen(m, long, 6), toklong), ("long prompt", lg)
            t2 = gen(m, ids); assert torch.equal(t2, tok)
            r[f"slots{rep['slots']}{'_pageable' if pageable else ''}"] = (df, lg, rep["hit_rate"], rep["misses"], rep["admitted"], rep["whole"])
            # a training step right after gives the layers back by itself
            g1 = grad(m, x); d1 = gdiff(g0, g1); assert sw._experts is None
            if not d1["equal"]: r.setdefault("grad_after", []).append((slots, pageable, d1)); print("GRAD after", slots, pageable, d1, flush=True)
            assert d1["equal"] or not sure, ("gradient differs", slots, pageable, d1)
            assert torch.equal(gen(m, ids), tok)
    sw.remove(); del m._unsloth_block_swap, layers._unsloth_block_swap; assert torch.equal(gen(m, ids), tok)
    return r
def gguf():
    try: import pytest
    except ImportError:
        import types, importlib; from unittest.mock import MagicMock
        sys.modules["pytest"] = types.SimpleNamespace(importorskip=importlib.import_module, skip=lambda m: (_ for _ in ()).throw(RuntimeError(m)), fixture=lambda f=None, **k: f or (lambda g: g), mark=MagicMock())
    import test_gguf_packed_expert_shared_graph as T
    EMB[0] = DT; T._EXPERTS = 32; T._PLAN = T._PLAN * 3; p = pathlib.Path("tinygguf"); p.mkdir(exist_ok=True)
    m = T._load(p).to("cuda", DT); r = run(m, 512); print("RAM ok", r, flush=True); r["disk"] = run(m, 512, disk="30MB"); return r
def fam(repo, lora=False, **kw):
    def f():
        EMB[0] = DT if "GptOss" in repo or DT is torch.bfloat16 else torch.float32
        from unsloth import FastModel
        m, t = FastModel.from_pretrained(repo, max_seq_length=128, full_finetuning=False, **kw)
        stacks = {n: (type(p).__name__, tuple(p.shape), p.dtype) for n, p in m.named_parameters() if "experts" in n}
        print(repo, list(stacks.items())[:3], flush=True)
        if lora:   # LoRA on the expert stacks, with a B that is not zero
            m = FastModel.get_peft_model(m, r=4, lora_alpha=4, target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing=False)
            g = torch.Generator("cuda").manual_seed(0); names = [n for n, p in m.named_parameters() if "lora_" in n]
            for n, p in m.named_parameters():
                if "lora_B" in n: p.data.copy_(torch.randn(p.shape, generator=g, device="cuda", dtype=torch.float32) * 0.05)
            print("LORA on", sorted({n.split(".lora_")[0].split("layers.")[-1] for n in names})[:8], flush=True); assert any("experts" in n for n in names)
        for p in m.parameters(): p.requires_grad_(False)
        return run(m, 1000)
    return f
check("gguf", gguf)
check("qwen3moe_16bit", fam("trl-internal-testing/tiny-Qwen3MoeForCausalLM", load_in_4bit=False, dtype=DT))
check("qwen3moe_4bit", fam("trl-internal-testing/tiny-Qwen3MoeForCausalLM", load_in_4bit=True, dtype=DT))
check("gptoss_4bit", fam("trl-internal-testing/tiny-GptOssForCausalLM", load_in_4bit=True, dtype=DT))
Q = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"
check("qwen3moe_4bit_expert_lora", fam(Q, lora=True, load_in_4bit=True, dtype=DT))
check("qwen3moe_16bit_expert_lora", fam(Q, lora=True, load_in_4bit=False, dtype=DT))
check("qwen3moe_nvfp4", fam(Q, load_in_4bit="nvfp4", dtype=DT))
check("qwen3moe_mxfp4", fam(Q, load_in_4bit="mxfp4", dtype=DT))
check("qwen3moe_fp8", fam(Q, load_in_4bit=False, load_in_fp8=True, dtype=DT))
json.dump({"cases": out, "bad": bad, "has_experts": oe is not None, "zoo": unsloth_zoo.__file__, "core": unsloth.__file__, "torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__, "device": torch.cuda.get_device_name(0), "os": sys.platform}, open(os.environ.get("TINY_OUT", "tiny.json"), "w"), default=str); print("BAD", bad); sys.exit(bool(bad))
