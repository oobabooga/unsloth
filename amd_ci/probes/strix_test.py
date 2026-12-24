"""strix_test.py 4bit | 8bit | adamw_8bit | gguf : 20 steps of LoRA on Qwen3-0.6B on the installed Unsloth; prints one PASS or FAIL line."""
import os, sys, time, traceback
mode = sys.argv[1]; T0 = time.time()
def main():
    import importlib.metadata as md
    assert not [d for d in md.distributions() if (d.metadata["Name"] or "").lower() == "bitsandbytes"], "bitsandbytes is installed in this venv"
    import unsloth
    from unsloth import FastLanguageModel
    import torch, bitsandbytes as bnb
    assert "bnb_shim" in bnb.__file__, bnb.__file__
    eight = mode == "8bit"; torch.manual_seed(0)
    model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B", max_seq_length = 512, load_in_4bit = not eight, load_in_8bit = eight)
    from collections import Counter
    kinds = Counter(type(m).__name__ for m in model.modules()); want = "Linear8bitLt" if eight else "Linear4bit"
    assert kinds[want] >= 150, dict(kinds)  # the 4-bit upload keeps 12 of the 196 layers in 16-bit
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, random_state = 3407, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    import transformers
    names = ["Ada", "Bruno", "Chen", "Dana", "Emil", "Farah", "Goran", "Hana"]
    rows = [f"### Question:\nWhat is {i} times {i + 3}, and who asked?\n### Answer:\n{i} times {i + 3} is {i * (i + 3)}. {names[i % 8]} asked, on day {i % 28 + 1} of the month." + tok.eos_token for i in range(48)]
    steps = 5 if mode == "gguf" else 20; times = []
    class Clock(transformers.TrainerCallback):
        def on_step_begin(self, *a, **k): torch.cuda.synchronize(); self.t = time.time()
        def on_step_end(self, *a, **k): torch.cuda.synchronize(); times.append(time.time() - self.t)
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_dict({"text": rows}), callbacks = [Clock()], args = SFTConfig(
        output_dir = f"out_{mode}", dataset_text_field = "text", max_length = 512, dataset_num_proc = 1, per_device_train_batch_size = 2, max_steps = steps, learning_rate = 1e-3, warmup_steps = 0,
        logging_steps = 1, seed = 3407, report_to = "none", save_strategy = "no", optim = "adamw_torch" if mode in ("4bit", "8bit") else "adamw_8bit", bf16 = torch.cuda.is_bf16_supported(), fp16 = not torch.cuda.is_bf16_supported()))
    torch.cuda.reset_peak_memory_stats(); trainer.train()
    loss = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    opt = trainer.optimizer; opt = getattr(opt, "optimizer", opt); opt = f"{type(opt).__module__}.{type(opt).__name__}"
    assert loss[-1] < loss[0] * 0.8, loss
    if mode in ("adamw_8bit", "gguf"): assert "bitsandbytes" in opt or "8bit" in opt.lower(), opt
    text = f"loss {loss[0]:.4f} -> {loss[-1]:.4f}, {want} x {kinds[want]}, optimizer {opt}, {sorted(times)[len(times) // 2]:.3f} s per step, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
    if mode == "gguf":
        model.save_pretrained_gguf("gguf_out", tok, quantization_method = "q8_0")
        files = [os.path.join(d, f) for d, _, fs in os.walk(".") for f in fs if f.endswith(".gguf")]
        assert files, "no .gguf was written"
        file = max(files, key = os.path.getmtime); size = os.path.getsize(file) / 2**20
        assert open(file, "rb").read(4) == b"GGUF" and size > 500, (file, size)
        text += f", {os.path.basename(file)} {size:.0f} MB"
    try:
        import psutil
        native = [m.path for m in psutil.Process().memory_maps() if "libbitsandbytes" in m.path.lower()]
    except Exception: native = []
    assert not native, native
    from unsloth import _triton_off
    print(f"PASS {mode}: {text}, Triton {'OFF' if _triton_off.IS_OFF else 'on'}, total {time.time() - T0:.0f} s", flush = True)
if __name__ == "__main__":
    try: main()
    except BaseException as e: traceback.print_exc(); print(f"FAIL {mode}: {type(e).__name__}: {str(e)[:300]}", flush = True); sys.exit(1)
