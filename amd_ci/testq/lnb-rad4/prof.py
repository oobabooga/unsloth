"""python prof.py pkg|ours : where a 4-bit answer step spends its time on this card."""
import os, sys, time, zlib, cProfile, pstats, io, collections
arm = sys.argv[1]; os.environ["UNSLOTH_BNB_SHIM"] = "0" if arm == "pkg" else "1"; os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import unsloth, torch, bitsandbytes as bnb
from unsloth import FastLanguageModel
from unsloth.kernels import utils as U
sync = torch.cuda.synchronize; print("##", arm, bnb.__file__, torch.cuda.get_device_name(0), torch.__version__, flush = True)
assert bool(getattr(bnb, "__unsloth_shim__", False)) == (arm != "pkg")
def med(f, n = 7):
    t = sorted(f() for _ in range(n)); return t[n // 2]
def layer(N, K, M, call, n = 300):
    """host us per call (time to hand over), and us per call until the card is done"""
    def one():
        sync(); t = time.perf_counter()
        for _ in range(n): call()
        h = time.perf_counter() - t; sync(); return (h / n * 1e6, (time.perf_counter() - t) / n * 1e6)
    one(); r = sorted((one() for _ in range(5)), key = lambda x: x[1])[2]; return r
def setup(N, K, dtype = torch.bfloat16):
    torch.manual_seed(0); W = torch.randn(N, K).cuda() * .02
    m = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dtype, quant_type = "nf4", compress_statistics = True); m.weight = bnb.nn.Params4bit(W.cpu(), requires_grad = False, quant_type = "nf4", compress_statistics = True); return m.cuda()
m, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-1.7B", max_seq_length = 512, load_in_4bit = True); tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
FastLanguageModel.for_inference(m)
P = [f"### Instruction:\nWrite a long story about {a} {b}.\n\n### Response:\n" for a in ("a red", "a very old", "my quiet", "the last") for b in ("fox", "clock on the wall", "town by the sea", "gardener")]
def gen(ids, n = 64):
    sync(); t = time.time(); m.generate(**ids, max_new_tokens = n, min_new_tokens = n, do_sample = False); sync(); return time.time() - t
for n in (1, 2, 4, 8, 16):
    ids = tok(P[:n], return_tensors = "pt", padding = True).to("cuda"); gen(ids); gen(ids); print(f"{arm} gen {n} prompts: {64 * n / med(lambda: gen(ids), 5):.1f} tok/s, words {zlib.crc32(str(m.generate(**ids, max_new_tokens = 64, min_new_tokens = 64, do_sample = False).tolist()).encode())}, one {U.SHIM_ROWS_STATS['one']}, {torch.cuda.max_memory_allocated() / 2**30:.3f} GB", flush = True)
    if n > 1 and "short" in sys.argv: continue
    if n == 8:
        p = cProfile.Profile(); p.enable(); gen(ids); p.disable(); s = io.StringIO(); pstats.Stats(p, stream = s).sort_stats("tottime").print_stats(16); print("\n".join(l[:170] for l in s.getvalue().splitlines()[4:26]), flush = True)
m = FastLanguageModel.get_peft_model(m, r = 16, lora_alpha = 16, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], random_state = 0)
torch.manual_seed(0)
with torch.no_grad():
    for name, p in m.named_parameters():
        if "lora_B" in name: p.normal_(0, 1e-4)
FastLanguageModel.for_inference(m)
for n in (1, 4, 8):
    ids = tok(P[:n], return_tensors = "pt", padding = True).to("cuda"); gen(ids); gen(ids); print(f"{arm} lora {n} prompts: {64 * n / med(lambda: gen(ids), 5):.1f} tok/s, words {zlib.crc32(str(m.generate(**ids, max_new_tokens = 64, min_new_tokens = 64, do_sample = False).tolist()).encode())}", flush = True)
