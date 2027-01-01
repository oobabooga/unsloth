"""Export table: tiny random models of the expert families, saved in every way, loaded again in a new process, every weight compared.

python monday_exports.py [--tag new] [--out DIR] [--families gpt_oss,gemma4,...] [--formats 16bit,fp8,nvfp4,mxfp4] [--jobs 3] [--online 1]

No downloads and no other files. Runs on the card if there is one, else on the CPU. Lines:
  EXPORT <tag> <family> | <format>: <save> ok ... | RIGHT 15 of 15 (or NOT RIGHT ...), one per family as soon as it is done, and the whole story of each failed cell below.
  LOST = it was written, but does not come back right; STOPS = the save ended with an error; VOID = two trees in one line.
Formats = how the experts are held in memory. Saves:
  merged   save_pretrained_merged(merged_16bit) with a LoRA on attention and experts
  gguf     the 16-bit files that save_pretrained_gguf gives to the converter, same LoRA (the converter itself does not run)
  plain    save_pretrained_merged(merged_16bit) without a LoRA
  save     save_pretrained(state_dict = a deepcopy taken before the live weights were set to zero)
  trained  merged, with the layer norms trained beside the LoRA (16bit only)
  (gpt-oss with a LoRA on the experts cannot keep its MXFP4: 16 bits with a message is right)
  to_fp8 / to_nvfp4 / to_mxfp4   the merged LoRA written in that format: save_method torchao_fp8 / nvfp4 / mxfp4 (16bit only). nvfp4 and mxfp4 need
           llm-compressor: "no" without it, --online 1 lets Unsloth fetch it into a folder of this run
"no" = refused with a message, which is not a loss. Exit code 1 when a weight is lost, wrong or newly initialized, or a save stops in an unexpected way.
"""
import argparse, copy, glob, json, os, shutil, subprocess, sys, tempfile, time, traceback, types
FAMILIES = "deepseek_v41 nemochonk qwen4_moe gpt_oss gemma4 qwen3_moe qwen4_exp".split()
FORMATS = "16bit fp8 nvfp4 mxfp4".split()
SAVES = "merged gguf plain save trained to_fp8 to_nvfp4 to_mxfp4".split()
ONCE = ("trained", "to_fp8", "to_nvfp4", "to_mxfp4")  # of the 16bit model only
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1"); os.environ.setdefault("UNSLOTH_MERGE_ROUNDING", "nearest")


def config(fam):
    import transformers as T
    S = dict(vocab_size = 256, hidden_size = 64, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 32, tie_word_embeddings = False, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2)
    if fam == "gpt_oss": return T.GptOssConfig(**S, num_local_experts = 4, num_experts_per_tok = 2, layer_types = ["sliding_attention", "full_attention"])
    if fam == "qwen3_moe": return T.Qwen3MoeConfig(**S, moe_intermediate_size = 64, num_experts = 4, num_experts_per_tok = 2)
    if fam == "qwen4_moe": return T.AutoConfig.for_model("qwen4_moe_text", **S, moe_intermediate_size = 64, shared_expert_intermediate_size = 64, num_experts = 4, num_experts_per_tok = 2, layer_types = ["full_attention"] * 2)
    if fam == "gemma4":
        rope = dict(full_attention = dict(partial_rotary_factor = 0.25, rope_theta = 1e6, rope_type = "proportional"), sliding_attention = dict(rope_theta = 1e4, rope_type = "default"))
        return T.Gemma4TextConfig(vocab_size = 256, hidden_size = 256, num_attention_heads = 4, head_dim = 64, global_head_dim = 64, max_position_embeddings = 512, sliding_window = 8, tie_word_embeddings = True, bos_token_id = 2, eos_token_id = 1, pad_token_id = 0, rope_parameters = rope,
            num_hidden_layers = 4, layer_types = ["sliding_attention"] * 3 + ["full_attention"], num_key_value_heads = 2, num_global_key_value_heads = 1, attention_k_eq_v = True, intermediate_size = 256, enable_moe_block = True, num_experts = 4, top_k_experts = 2, moe_intermediate_size = 256, hidden_size_per_layer_input = 0)
    if fam == "qwen4_exp":
        rope = dict(rope_type = "default", rope_theta = 1e4, mrope_section = [3, 3, 2], mrope_interleaved = True, partial_rotary_factor = 0.25)
        return T.AutoConfig.for_model("qwen4_exp_text", vocab_size = 256, hidden_size = 256, num_hidden_layers = 4, layer_types = ["linear_attention"] * 3 + ["full_attention"], full_attention_interval = 4, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, linear_num_key_heads = 2, linear_num_value_heads = 4,
            linear_key_head_dim = 32, linear_value_head_dim = 64, linear_conv_kernel_dim = 4, num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 256, shared_expert_intermediate_size = 256, hc_count = 4, hc_lowrank = 32, indexer_n_heads = 2, indexer_kv_heads = 1, indexer_head_dim = 32, indexer_budget = 16,
            indexer_compress_ratio = 4, ple_layer_ids = [2], ngram_size = 3, heads_per_ngram = 8, ple_embed_dim = 512, ple_conv_kernel_size = 4, ngram_vocab_size_base = 97, output_gate_type = "sigmoid", max_position_embeddings = 512, rope_parameters = rope, tie_word_embeddings = False, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2)
    if fam == "deepseek_v41":
        from unsloth.models.deepseek_v41.configuration import DeepseekV41Config
        return DeepseekV41Config(text_config = dict(vocab_size = 512, hidden_size = 64, moe_intermediate_size = 32, num_hidden_layers = 6, num_attention_heads = 2, head_dim = 32, qk_rope_head_dim = 8, q_lora_rank = 32, o_groups = 2, o_lora_rank = 16, n_routed_experts = 4, num_experts_per_tok = 2, sliding_window = 8,
            compress_ratios = [0, 0, 2, 2, 1, 1, 0], kv_source_layer_ids = [2, 4], index_source_layer_ids = [2, 3, 4, 5], candidate_source_layer_id = 4, candidate_topk_blocks = 2, candidate_block_size = 2, index_n_heads = 2, index_head_dim = 16, index_topk = 3, engram_layer_ids = [], num_nextn_predict_layers = 1, max_position_embeddings = 1024))
    from unsloth.models.nemochonk.configuration import NemoChonkConfig
    return NemoChonkConfig(vocab_size = 256, hidden_size = 64, intermediate_size = 96, layer_pattern = "M-M*EME*E", num_attention_heads = 4, head_dim = 32, index_n_heads = 2, index_head_dim = 32, index_topk = 12, linear_num_heads = 2, linear_key_head_dim = 32, linear_value_head_dim = 32,
        n_routed_experts = 8, num_experts_per_tok = 3, moe_intermediate_size = 128, moe_latent_size = 32, max_position_embeddings = 512, pad_token_id = 0)


def model_class(fam):
    if fam == "deepseek_v41":
        from unsloth.models.deepseek_v41 import register_deepseek_v41; register_deepseek_v41()
        from unsloth.models.deepseek_v41.modeling import DeepseekV41ForCausalLM as C; return C
    if fam == "nemochonk":
        from unsloth.models.nemochonk import register_nemochonk; register_nemochonk()
        from unsloth.models.nemochonk.modeling import NemoChonkForCausalLM as C; return C
    from transformers import AutoModelForCausalLM as C; return C


def stacks(model):
    from unsloth_zoo.packed_experts import is_packed_expert_param as packed
    return [(n, m, k, p) for n, m in model.named_modules() for k, p in list(m._parameters.items()) if p is not None and k in ("gate_up_proj", "up_proj", "down_proj") and (p.dim() == 3 or packed(p))]


def values(model):
    import torch; from unsloth_zoo.packed_experts import is_packed_expert_param as packed
    return {n: (p.dequantize(torch.bfloat16) if packed(p) else p.detach().to(torch.bfloat16)).cpu().clone() for n, p in model.named_parameters()}


def load(fam, fmt, base):
    import torch; from unsloth_zoo import packed_experts as pe
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    m = model_class(fam).from_pretrained(base, dtype = torch.bfloat16).to(dev); first = values(m); found = stacks(m); assert found, "no expert stacks"
    for n, mod, k, p in found:
        if fmt == "16bit": continue
        turned = fam == "gpt_oss"; rows = (p.data.transpose(1, 2) if turned else p.data).float().contiguous()
        mod._parameters[k] = getattr(pe, "quantize_experts_" + dict(fp8 = "mxfp8").get(fmt, fmt))(rows, transposed = turned)
    return m, first


def with_lora(m, fam):
    import torch; from peft import LoraConfig, get_peft_model
    from unsloth.models.lora_merge import patch_peft_lora_merge; from unsloth_zoo.temporary_patches.mxfp4 import patch_peft_param_wrapper_mxfp4; from unsloth_zoo.temporary_patches.moe_utils import patch_param_wrapper_for_moe
    patch_peft_lora_merge(); patch_peft_param_wrapper_mxfp4(); patch_param_wrapper_for_moe()
    f = stacks(m); inner = f[0][0].split("layers.")[-1].split(".", 1)[-1]; at = {"deepseek_v41": "kv_proj"}.get(fam, "q_proj"); torch.manual_seed(3)
    p = get_peft_model(m, LoraConfig(r = 4, lora_alpha = 8, target_modules = [at], target_parameters = sorted({f"{inner}.{k}" for _, _, k, _ in f}), init_lora_weights = False))
    with torch.no_grad():
        for n, x in p.named_parameters():
            if "lora_" in n: x.mul_(0.3)
    return p


def merged_values(p, base):
    import torch; from peft.tuners.lora.layer import LoraLayer
    out, seen = dict(base), 0
    for n, l in p.get_base_model().named_modules():
        if isinstance(l, LoraLayer) and len(l.lora_A):
            d = l.get_delta_weight("default").detach().float().cpu(); k = n.replace(".base_layer", "") + "." + (getattr(l, "parameter_name", None) or "weight"); seen += 1
            assert k in base, k; out[k] = (base[k].float() + d.view(base[k].shape)).to(torch.bfloat16)
    assert seen > 2, "the LoRA sits on nothing"; return out


def tokenizer(folder):
    import tokenizers, transformers as T
    k = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t3")); k.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    t = T.PreTrainedTokenizerFast(tokenizer_object = k, unk_token = "t3", pad_token = "t0", eos_token = "t2", bos_token = "t1"); t.save_pretrained(folder); return t


def worker(fam, formats, saves, work):
    """Writes each cell to work/<fam>.<fmt>.<save>/ with want.pt beside it, and work/<fam>.json {cell: "" or why it stopped}."""
    import unsloth, torch; from unsloth import save as SV; from unsloth_zoo import saving_utils
    if not torch.cuda.is_available(): saving_utils.DEVICE_TYPE = "cpu"
    done = {}; base = f"{work}/{fam}.base"; C = model_class(fam); import transformers as T, unsloth_zoo
    print("ARM", unsloth.__version__, unsloth_zoo.__version__, T.__version__, *trees(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush = True)
    torch.manual_seed(0); c = config(fam); m = (T.AutoModelForCausalLM.from_config(c) if C is T.AutoModelForCausalLM else C(c)).to(torch.bfloat16); m.save_pretrained(base); del m; tk = tokenizer(f"{work}/{fam}.tk")
    class Files(Exception): pass
    def few():
        import datasets; return dict(calibration_dataset = datasets.Dataset.from_dict({"text": [" ".join(f"t{(i * 7 + j * 3) % 250 + 4}" for j in range(40)) for i in range(4)]}), num_calibration_samples = 4)
    for fmt in formats:
        for save in saves:
            if save in ONCE and fmt != "16bit": continue
            cell = f"{fmt}.{save}"; out = f"{work}/{fam}.{cell}"
            try:
                m, first = load(fam, fmt, base); live = values(m); tol = 0.0
                if save in ("merged", "gguf", *ONCE):
                    p = with_lora(m, fam); want = merged_values(p, first); tol = 6e-3; n = 0
                    if save == "trained":
                        with torch.no_grad():
                            for k, x in p.named_parameters():
                                if "norm" in k.lower() and "lora_" not in k and x.is_floating_point(): x.requires_grad_(True); x.data.mul_(1.5).add_(0.25); n += 1; want[k.replace("base_model.model.", "", 1)] = x.detach().to(torch.bfloat16).cpu().clone()
                        assert n, "no layer norms"
                    if save == "gguf":
                        def stop(*a, **k):
                            d = next(str(v) for v in [*a, *k.values()] if isinstance(v, (str, os.PathLike)) and os.path.exists(os.path.join(str(v), "config.json"))); shutil.copytree(d, out); raise Files()
                        keep, SV.save_to_gguf = SV.save_to_gguf, stop; p = SV.patch_saving_functions(p) or p
                        try: p.save_pretrained_gguf(f"{work}/{fam}.{cell}.g", tk, quantization_method = "q8_0")
                        except Exception:
                            if not os.path.exists(out): raise
                        finally: SV.save_to_gguf = keep
                    else: p = SV.patch_saving_functions(p) or p; tol = 0.15 if save.startswith("to_") else tol; p.save_pretrained_merged(out, tk, save_method = {"to_fp8": "torchao_fp8", "to_nvfp4": "nvfp4", "to_mxfp4": "mxfp4"}.get(save, "merged_16bit"), **(few() if save == "to_nvfp4" else {}))
                elif save == "plain": want = live; m = SV.patch_saving_functions(m) or m; m.save_pretrained_merged(out, tk, save_method = "merged_16bit")
                else:
                    want, sd = live, copy.deepcopy(m.state_dict())
                    with torch.no_grad():
                        for x in m.parameters(): x.data.zero_()
                    m.save_pretrained(out, state_dict = sd)
                torch.save((want, tol), f"{work}/{fam}.{cell}.want"); done[cell] = ""
            except BaseException as e:
                at = [f"{f.filename.split('/')[-1]}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)][-3:]; done[cell] = ("no: " if isinstance(e, NotImplementedError) or "cannot be" in str(e) else "STOPS: ") + f"{type(e).__name__}: {' '.join(str(e).split())[:300]} {at}"
            m = p = None; torch.cuda.empty_cache() if torch.cuda.is_available() else None
            json.dump(done, open(f"{work}/{fam}.json", "w"))


def trees():
    """The folders of both packages in this process, also where unsloth is not imported."""
    import importlib.util as u; return [str(u.find_spec(x).origin) for x in ("unsloth", "unsloth_zoo")]


def reload(fam, work, to):
    """A new process: plain Transformers; with Unsloth imported where Transformers has no class; FastLanguageModel for the files in FP8 / NVFP4 / MXFP4 (plain Transformers 5.27.1 reads NVFP4 experts without their global scale and the ones of Gemma 4 not at all). Prints CELL lines."""
    import torch
    if to or fam in ("deepseek_v41", "nemochonk"): import unsloth
    print("TREE", *trees(), flush = True); C = model_class(fam); done = {c: v for c, v in json.load(open(f"{work}/{fam}.json")).items() if (".to_" in c) == to}; norm = lambda d: {k.replace("model.language_model.", "model."): v for k, v in d.items()}
    from unsloth_zoo.packed_experts import is_packed_expert_param as packed
    def plain(p):
        if packed(p): return p.dequantize(torch.bfloat16).cpu()
        p = p.detach(); return (p.dequantize() if type(p).__module__.startswith("torchao") else p).cpu()
    def unpack(x):  # a linear layer held as two 4-bit floats per byte
        v = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6]); p, s, g = x.weight_packed.data.cpu(), x.weight_scale.data.cpu(), getattr(x, "weight_global_scale", None); c = torch.stack([p & 15, p >> 4], -1).flatten(1).long()
        s = torch.exp2(s.float() - 127) if s.dtype == torch.uint8 else s.float(); return torch.cat([v, -v])[c] * s.repeat_interleave(c.shape[1] // s.shape[1], 1) / (1 if g is None else g.data.cpu().float())
    compared = [0]
    for cell, why in done.items():
        if not why:
            try:
                want, tol = torch.load(f"{work}/{fam}.{cell}.want"); at = f"{work}/{fam}.{cell}"
                if to:  # the format lies in a folder of its own beside the 16-bit one
                    at = [d for d in sorted(glob.glob(at + "*")) if os.path.exists(d + "/config.json") and json.load(open(d + "/config.json")).get("quantization_config")] or [at] * (cell.endswith("to_mxfp4") and fam == "gpt_oss"); assert len(at) == 1, f"no folder in the format: {sorted(os.listdir(work))}"; at = at[0]
                if to:  # as a user opens them; Transformers alone does not join the experts of each family
                    [shutil.copy(f"{work}/{fam}.tk/{x}", at) for x in os.listdir(f"{work}/{fam}.tk") if not os.path.exists(f"{at}/{x}")]
                    info = {}; m = unsloth.FastLanguageModel.from_pretrained(at, max_seq_length = 64, load_in_4bit = False, dtype = torch.bfloat16)[0]
                else: m, info = C.from_pretrained(at, output_loading_info = True, dtype = torch.bfloat16, device_map = {"": "cpu"})
                got, want = norm({**{n: plain(p) for n, p in m.named_parameters()}, **{n + ".weight": unpack(x) for n, x in m.named_modules() if getattr(x, "weight_packed", None) is not None}}), norm(want)
                bad = {k: sorted(map(str, v))[:3] for k, v in info.items() if [x for x in v if not (to and "input_global_scale" in str(x))]}  # the scale of the activations of an expert, no weight
                lost = [k for k in want if k not in got]
                off = [k for k in want if k in got and (got[k].shape != want[k].shape or (got[k].float() - want[k].float()).norm() > tol * want[k].float().norm() + 1e-9)]
                still = not to and json.load(open(at + "/config.json")).get("quantization_config")
                if to: why = f"{len([1 for v in m.state_dict().values() if type(v) is not torch.Tensor])} weights held in the format, dtypes {sorted({str(v.dtype) for v in m.state_dict().values()})}"; print(cell, os.path.basename(at), why)
                compared[0] += len(want); why = "ok" if not (bad or lost or off or still) else f"LOST: loading info {bad}, absent {len(lost)} {lost[:2]}, other values {len(off)} of {len(want)} {off[:3]}{', config still quantized' if still else ''}"
            except BaseException as e: why = f"LOST: does not load: {type(e).__name__}: {' '.join(str(e).split())[:300]}"
        print("CELL", json.dumps([cell, why]), flush = True)
    print("COMPARED", compared[0], flush = True)


def family(fam, a, work):
    me = [sys.executable, os.path.abspath(__file__)]; t = time.time(); logs = []
    def child(*args):
        r = subprocess.run([*me, *args], capture_output = True, text = True, errors = "replace", timeout = 420); logs.append(r.stdout[-30000:] + r.stderr[-30000:]); return r
    first = child("--worker", fam, "--work", work, "--formats", a.formats, "--saves", a.saves); rest = [child("--reload", fam, "--work", work, "--saves", s) for s in ["all", "to"][: 1 + ("to_" in a.saves)]] if os.path.exists(f"{work}/{fam}.json") else [first]
    cells = dict(json.loads(l[5:]) for r in rest for l in r.stdout.splitlines() if l.startswith("CELL [")); arm = next((l for l in first.stdout.splitlines() if l.startswith("ARM ")), "ARM unknown")
    wanted = [f"{f}.{s}" for f in a.formats.split(",") for s in a.saves.split(",") if s not in ONCE or f == "16bit"]
    for c in wanted: cells.setdefault(c, "STOPS: the process ended: " + " ".join((next((r for r in [first, *rest] if r.returncode), rest[-1])).stderr[-300:].split()))
    ok = sum(v == "ok" for v in cells.values()); no = sum(v.startswith("no:") for v in cells.values()); bad = {c: v for c, v in cells.items() if v != "ok" and not v.startswith("no:")}
    say = lambda r, k: [l.split()[1:] for l in r.stdout.splitlines() if l.startswith(k + " ")]; seen = sum(int(x[0]) for r in rest for x in say(r, "COMPARED")); made = arm.split()[4:6]
    if other := [x for r in rest for x in say(r, "TREE") if x != made]: bad["tree"] = f"VOID: saved by {made}, loaded with {other[0]}"
    parts = [f"{f}: " + " ".join(s + " " + ("ok" if cells[f"{f}.{s}"] == "ok" else "no" if cells[f"{f}.{s}"].startswith("no:") else cells[f"{f}.{s}"].split(":")[0]) for s in a.saves.split(",") if f"{f}.{s}" in cells) for f in a.formats.split(",")]
    line = f"EXPORT {a.tag} {fam} | " + " | ".join(parts) + " | " + (f"RIGHT {ok} of {ok}" if not bad else f"NOT RIGHT {len(bad)} of {ok + len(bad)}") + (f", refused {no}" if no else "") + f" | {seen} weights compared in bf16" + f" | {time.time() - t:.0f} s"
    if a.out: open(f"{a.out}/exports.{a.tag}.{fam}.log", "w").write("\n".join([arm, line, *(f"{c} {v}" for c, v in cells.items()), *logs]))
    return arm, line, bad, {c: v for c, v in cells.items() if v.startswith("no:")}


def main():
    q = argparse.ArgumentParser(); [q.add_argument(f"--{n}", default = d) for n, d in dict(tag = "new", out = "", families = ",".join(FAMILIES), formats = ",".join(FORMATS), saves = ",".join(SAVES), jobs = "3", online = "", keep = "", worker = "", reload = "", work = "").items()]; a = q.parse_args()
    if a.worker: return worker(a.worker, a.formats.split(","), a.saves.split(","), a.work)
    if a.reload: return reload(a.reload, a.work, a.saves == "to")
    a.out and os.makedirs(a.out, exist_ok = True); work = tempfile.mkdtemp(prefix = "exports_"); lost = 0; t = time.time()
    if a.online:  # as for a user: Unsloth fetches llm-compressor once into a folder of this run
        os.environ.update(HF_HUB_OFFLINE = "0", UNSLOTH_HOME = f"{work}/home"); r = subprocess.run([sys.executable, "-c", "import unsloth, transformers; from unsloth.utils.llm_compressor_folder import llm_compressor_folder as f; print(f(transformers.__version__))"], capture_output = True, text = True); print("EXPORTS llm-compressor:", (r.stdout + r.stderr)[-200:].strip().splitlines()[-1:], f"{time.time() - t:.0f} s", flush = True)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    def one(f):
        try: return family(f, a, work)
        except BaseException as e: why = f"STOPS: {type(e).__name__}: {' '.join(str(e).split())[-200:]}"; return "ARM unknown", f"EXPORT {a.tag} {f} | stops | NOT RIGHT", {"family": why}, {}
    try:
        with ThreadPoolExecutor(int(a.jobs)) as pool:
            for done in as_completed([pool.submit(one, f) for f in a.families.split(",")]):
                arm, line, bad, no = done.result(); print(arm); print(line, flush = True); lost += len(bad)
                for c, v in [*bad.items(), *list(no.items())[:1]]: print(f"  {c} {v}"[:900], flush = True)
    finally: print("KEPT", work) if a.keep else shutil.rmtree(work, ignore_errors = True)
    print(f"EXPORTS {a.tag} {'RIGHT' if not lost else f'NOT RIGHT {lost} cells'} in {time.time() - t:.0f} s"); sys.exit(lost > 0)


if __name__ == "__main__": main()
