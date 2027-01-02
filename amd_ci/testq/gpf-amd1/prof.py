# prof.py MODE MODEL BITS OUT [STEPS]: where the first training steps spend their time. MODE: grpo_pic, grpo_text, sft_pic, sft_text.
# A second thread reads the Python stacks 20 times a second and adds up seconds per (step, stack): nothing in the training is wrapped.
import os, sys, time, json, threading, collections, warnings, math; warnings.filterwarnings("ignore")
T0 = time.time(); MODE, MODEL, BITS, OUT = sys.argv[1:5]; STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 10
STEP, TR, W, CUR, TIMES = [-1], [None], collections.Counter(), {}, {}; STOP = threading.Event(); MAIN = threading.main_thread().ident
def name(f):
    c = f.f_code; return "/".join(c.co_filename.split("/")[-2:]) + ":" + getattr(c, "co_qualname", c.co_name)
def stack(f):
    s = []
    while f is not None: s.append(name(f)); f = f.f_back
    return s[::-1]
def sample():
    me = threading.get_ident(); last = time.time()
    while not STOP.wait(0.05):
        fr = sys._current_frames(); now = time.time(); m = fr.get(MAIN)
        if TR[0] is not None:
            g = TR[0].state.global_step
            if g != STEP[0]: STEP[0] = g; TIMES[g] = now - T0
        s = stack(m) if m else ["?"]
        if s and "_engine_run_backward" in s[-1]:
            best = []
            for t, f in fr.items():
                if t in (me, MAIN): continue
                x = stack(f)
                if any(("autograd/function" in y or "_dynamo" in y or "_inductor" in y or "checkpoint" in y) for y in x) and not x[0].startswith("lib/threading") and len(x) > len(best): best = x
            s = s + ["<engine>"] + best
        W[(STEP[0], ";".join(s))] += now - last; last = now
threading.Thread(target = sample, daemon = True).start()
import torch
COMP = []; import torch._dynamo.convert_frame as cf; real = cf._compile
def _compile(code, *a, **k):
    t = time.time()
    try: return real(code, *a, **k)
    finally: COMP.append((STEP[0], "dynamo", "/".join(code.co_filename.split("/")[-2:]) + f":{code.co_firstlineno}:{code.co_name}", round(t - T0, 2), round(time.time() - t, 2)))
cf._compile = _compile
try:
    import triton, triton.compiler, triton.compiler.compiler as tc; treal = tc.compile
    def tcompile(src, *a, **k):
        t = time.time()
        try: return treal(src, *a, **k)
        finally: COMP.append((STEP[0], "triton", str(getattr(src, "name", "?")), round(t - T0, 2), round(time.time() - t, 2)))
    tc.compile = tcompile; triton.compiler.compile = tcompile
except Exception as e: print("no triton", e)
import unsloth, unsloth_zoo, transformers, trl
from unsloth import FastVisionModel, is_bfloat16_supported as is_bf16_supported
cuda = torch.cuda.is_available(); bf = cuda and is_bf16_supported()
print("VERSIONS", sys.argv[1:], unsloth.__version__, unsloth.__file__, unsloth_zoo.__file__, "tf", transformers.__version__, "trl", trl.__version__, "torch", torch.__version__, torch.cuda.get_device_name(0) if cuda else "cpu", os.cpu_count(), "cpus", flush = True)
from PIL import Image, ImageDraw
def pic(i, size):
    im = Image.new("RGB", size, ((40 * i) % 255, 90, 160)); d = ImageDraw.Draw(im)
    for k in range(6): d.ellipse([(37 * k + 11 * i) % size[0], (53 * k) % size[1], (37 * k + 11 * i) % size[0] + 60, (53 * k) % size[1] + 40], fill = (255 - 30 * k, 20 * k, (70 * i) % 255))
    return im
T = lambda s: {"type": "text", "text": s}; BIG = os.environ.get("SIDE"); S = int(BIG or 512)
# Steps 1 to 6: one picture size, questions of other lengths. From step 7: other picture sizes too.
size = lambda i: (S, S) if i < 6 else [(S, S * 3 // 4), (S * 3 // 4, S), (S // 2, S)][i % 3]
ask = lambda i: "How many circles are in this picture, and which colors do they have?" + " Look at every corner first." * (i % 4)
if os.environ.get('REH'):  # rehearsal on a processor, where our loader takes no pictures
    from transformers import AutoModelForImageTextToText, AutoProcessor; from peft import LoraConfig, get_peft_model
    p = AutoProcessor.from_pretrained(MODEL); m = get_peft_model(AutoModelForImageTextToText.from_pretrained(MODEL, dtype = torch.float32), LoraConfig(target_modules = ['q_proj', 'v_proj']))
else:
    m, p = FastVisionModel.from_pretrained(MODEL, max_seq_length = 2048, load_in_4bit = BITS == "4bit", use_gradient_checkpointing = "unsloth")
    m = FastVisionModel.get_peft_model(m, finetune_vision_layers = MODE == "sft_pic", finetune_language_layers = True, r = 16, lora_alpha = 16, random_state = 3407)
from datasets import Dataset; seen = []; P = "pic" in MODE
common = dict(max_steps = STEPS, learning_rate = 1e-4, logging_steps = 1, report_to = "none", output_dir = OUT + "_o", save_strategy = "no", optim = "adamw_torch", fp16 = cuda and not bf, bf16 = bf, seed = 3407)
if MODE.startswith("grpo"):
    from trl import GRPOTrainer, GRPOConfig; d = {"prompt": [[{"role": "user", "content": ([{"type": "image"}] if P else []) + [T(ask(i))]}] for i in range(STEPS)]}
    if P: d["image"] = [pic(i, size(i)) for i in range(STEPS)]
    def reward(completions, **kw): seen.append([str(c[0]["content"] if isinstance(c, list) else c)[:60] for c in completions]); return [len(str(c)) % 7 + k for k, c in enumerate(completions)]
    t = GRPOTrainer(model = m, processing_class = p, reward_funcs = [reward], train_dataset = Dataset.from_dict(d), args = GRPOConfig(per_device_train_batch_size = 2, num_generations = 2, max_completion_length = int(os.environ.get("NEW", 64)), shuffle_dataset = False, **common))
else:
    from trl import SFTTrainer, SFTConfig; from unsloth.trainer import UnslothVisionDataCollator; collate = (lambda r: p.apply_chat_template([x['messages'] for x in r], tokenize = True, return_dict = True, return_tensors = 'pt', processor_kwargs = {'padding': True})) if os.environ.get('REH') else UnslothVisionDataCollator(m, p)
    rows = [{"messages": [{"role": "user", "content": ([{"type": "image", "image": pic(i, size(i // 2))}] if P else []) + [T(ask(i // 2))]}, {"role": "assistant", "content": [T("There are six circles. " * (3 + i % 3))]}]} for i in range(2 * STEPS)]
    t = SFTTrainer(model = m, processing_class = p, data_collator = collate, train_dataset = rows, args = SFTConfig(per_device_train_batch_size = 2, remove_unused_columns = False, dataset_text_field = "", dataset_kwargs = {"skip_prepare_dataset": True}, max_length = 2048, **common))
if cuda: torch.cuda.reset_peak_memory_stats()
START = time.time() - T0; STEP[0] = 0; TIMES[0] = START; TR[0] = t; t.train(); END = time.time() - T0; STOP.set(); time.sleep(0.1)
hist = [h for h in t.state.log_history if "loss" in h]; keep = {k: [h.get(k) for h in hist] for k in ("loss", "grad_norm", "completion_length", "completions/mean_length")}
peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0
json.dump(dict(argv = sys.argv, start = START, end = END, times = TIMES, comp = COMP, peak = peak, hist = keep, seen = seen, w = [[s, k, round(v, 3)] for (s, k), v in W.most_common()]), open(OUT + ".json", "w"))
print("PEAK MiB", round(peak), "REWARD CALLS", len(seen), "\nHIST", json.dumps(keep), "\nFIRST ANSWER", seen[:1]); print("FINISHED", sys.argv[1:], round(time.time() - T0), "s", flush = True)
