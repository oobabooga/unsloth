"""Q4X cloud job: tiny Qwen4-35B-A3B copies, every training variant with a compile / kernel census, then the GPU
export cell (full GGUF + LoRA GGUF, greedy tokens vs llama.cpp) and GGUF-file training on the tiny copy.

usage: cloud_job.py --u-sha SHA --z-sha SHA [--only a,b] [--skip-export]
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--u-sha", required=True)
ap.add_argument("--z-sha", required=True)
ap.add_argument("--only", default="")
ap.add_argument("--skip-export", action="store_true")
ap.add_argument("--arms", default="arms1.txt")
ap.add_argument("--z-diff", default="", help="diff applied to a z_h copy of the zoo tree (arms pick it with PYTHONPATH=@J@/u:@J@/z_h)")
ap.add_argument("--skip-gguf-train", action="store_true")
ap.add_argument("--skip-install", action="store_true", help="deps already installed (AMD CI venv): only install the two trees")
args = ap.parse_args()
J = os.path.abspath(os.getcwd()); HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
ART = os.path.join(J, "artifacts"); os.makedirs(ART, exist_ok=True)
T0 = time.time(); S = {"args": vars(args)}


def log(*a):
    print(f"[job {time.time() - T0:6.0f}s]", *a, flush=True)


def save():
    json.dump(S, open(os.path.join(ART, "job.json"), "w"), indent=1, default=str)


def sh(cmd, env=None, check=True, timeout=None):
    log("+", cmd[:300])
    try:
        p = subprocess.run(cmd, shell=True, env=env, text=True, capture_output=True, timeout=timeout)
        out = (p.stdout or "") + (p.stderr or ""); rc = p.returncode
    except subprocess.TimeoutExpired as e:
        out = str(e.stdout or "")[-5000:] + "\nTIMEOUT"; rc = -9
    print(out[-3000:], flush=True)
    log(f"  rc={rc}")
    if check and rc:
        S.setdefault("errors", []).append(cmd[:200]); save(); raise SystemExit(f"FAILED {cmd[:200]}")
    return rc, out


sh(f"git clone -q https://github.com/unslothai/unsloth u && git -C u checkout -q {args.u_sha} && git -C u log -1 --format='%H %s'")
sh(f"git clone -q https://github.com/unslothai/unsloth-zoo z && git -C z checkout -q {args.z_sha} && git -C z log -1 --format='%H %s'")
if not args.skip_install:
    sh(f"{PY} -m pip install -q 'transformers==5.26.0' 'trl==1.19.0' 'peft==0.22.0' accelerate bitsandbytes datasets 'gguf>=0.19' "
       "sentencepiece protobuf hf_transfer hf_xet tiktoken pillow msgspec cut_cross_entropy torchao einops psutil kernels "
       "flash-linear-attention tyro 2>&1 | tail -3")
    sh(f"TV=$({PY} -c 'import torch; v=torch.__version__; print(v.split(\"+\")[0], v.split(\"+\")[1] if \"+\" in v else \"\")'); set -- $TV; "
       f"{PY} -m pip install -q \"torch==$1\" torchvision ${{2:+--index-url https://download.pytorch.org/whl/$2 --extra-index-url https://pypi.org/simple}} 2>&1 | tail -2", check=False)
if args.z_diff:
    shutil.copytree("z", "z_h", symlinks=True)
    sh(f"git -C z_h apply {HERE}/{args.z_diff} && git -C z_h diff --stat")
sh(f"{PY} -m pip install -q --no-deps --force-reinstall --no-cache-dir ./z ./u 2>&1 | tail -2")
ENV = dict(os.environ, PYTHONPATH=f"{J}/u:{J}/z", UNSLOTH_DISABLE_AUTO_UPDATES="1")
_, o = sh(f"{PY} -c 'import torch, transformers, trl, peft; print(\"V\", torch.__version__, transformers.__version__, trl.__version__, peft.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())'", env=ENV)
S["versions"] = [l for l in o.splitlines() if l.startswith("V ")]
_, o = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2; df -h / | tail -1", check=False)
S["machine"] = o[-800:]; save()

# models
sh(f"{PY} -c \"from huggingface_hub import snapshot_download; snapshot_download('unsloth/Qwen4-35B-A3B', local_dir='cfg_q4m', "
   f"allow_patterns=['*.json', '*.py', 'tokenizer*', 'tokenizer-compat/*', 'tiktoken.model', 'LICENSE'], ignore_patterns=['model.safetensors.index.json'])\"")
M = os.path.join(J, "models")
sh(f"{PY} {HERE}/make_tiny.py cfg_q4m {M} 2>&1 | grep -E 'M$|filled|keys'", env=ENV)
sh(f"{PY} -c \"import shutil, torch; from safetensors.torch import load_file, save_file; shutil.copytree('{M}/q4m', '{M}/q4m_peaky'); "
   f"sd = load_file('{M}/q4m_peaky/model.safetensors'); sd['lm_head.weight'] = (sd['lm_head.weight'].float() * 50).to(torch.bfloat16); "
   f"save_file(sd, '{M}/q4m_peaky/model.safetensors', metadata={{'format': 'pt'}})\"", env=ENV)

# small Qwen3 (head_dim 64) for the FlexAttention saved-attention probe
sh(f"{PY} -c \"import torch, transformers as T; tok = T.AutoTokenizer.from_pretrained('trl-internal-testing/tiny-Qwen3ForCausalLM'); "
   f"c = T.Qwen3Config(vocab_size=len(tok), hidden_size=256, intermediate_size=512, num_hidden_layers=4, num_attention_heads=4, "
   f"num_key_value_heads=2, head_dim=64, max_position_embeddings=4096, tie_word_embeddings=False); torch.manual_seed(0); "
   f"m = T.Qwen3ForCausalLM(c).to(torch.bfloat16); m.save_pretrained('{M}/qwen3_small'); tok.save_pretrained('{M}/qwen3_small'); print('qwen3_small ok')\"", env=ENV, check=False)
# training arms
O = os.path.join(J, "out1")
spec = open(os.path.join(HERE, args.arms)).read().replace("temp/q4x/models", M).replace("temp/q4x/out1", O).replace("@J@", J)
open(os.path.join(J, "arms.txt"), "w").write(spec)
only = f" {args.only}" if args.only else ""
sh(f"{PY} -u {HERE}/run_arms.py {J}/arms.txt {O}{only} 2>&1 | tail -60", env=ENV, check=False, timeout=4 * 3600)


def collect():
    for d in glob.glob(f"{O}/*/"):
        n = os.path.basename(d.rstrip("/"))
        if not os.path.exists(f"{d}/result.json"):
            continue
        os.makedirs(f"{ART}/arms/{n}", exist_ok=True)
        for f in ("result.json", "log.txt"):
            if os.path.exists(f"{d}/{f}"):
                shutil.copy(f"{d}/{f}", f"{ART}/arms/{n}/{f}")
    if os.path.exists(f"{O}/summary.json"):
        shutil.copy(f"{O}/summary.json", f"{ART}/summary.json")


collect()
# merged 16-bit reload in stock transformers (fresh process) vs the trained adapter's logits
if os.path.isdir(f"{O}/merged_q4m16"):
    rc, out = sh(f"{PY} -c \"import torch; from transformers import AutoModelForImageTextToText as A; r = torch.load('{O}/q4m_16/ref_logits.pt'); "
                 f"m = A.from_pretrained('{O}/merged_q4m16', dtype=torch.bfloat16).cuda().eval(); "
                 f"lg = m(input_ids=r['ids'].cuda()).logits.float().cpu(); ref = r['logits']; "
                 f"print('RELOAD rel', ((lg - ref).norm() / ref.norm()).item(), 'argmax', (lg.argmax(-1) == ref.argmax(-1)).float().mean().item())\" 2>&1 | grep -E 'RELOAD|Error|missing|unexpected' | tail -5", check=False)
    S["merged_reload"] = out[-1500:]; save()
if args.skip_export:
    save(); sys.exit(0)

# export cell (GPU path): full GGUF + LoRA GGUF from the trained peaky adapter; base GGUF for the LoRA
E = os.path.join(J, "exp")
S["export"] = {}
for tag, src in (("base", f"{M}/q4m_peaky"), ("trained", f"{O}/adapter_peaky")):
    if not os.path.exists(src):
        S["export"][tag] = {"rc": None, "json": None, "note": "no source"}; continue
    rc, out = sh(f"{PY} -u {HERE}/export_gguf.py {src} {E}/{tag} q8_0,f16 2>&1 | grep -vE 'Warning|^W1' | tail -40", env=ENV, check=False, timeout=3600)
    S["export"][tag] = {"rc": rc, "json": json.load(open(f"{E}/{tag}/export.json")) if os.path.exists(f"{E}/{tag}/export.json") else None}
    save()
bins = glob.glob(os.path.expanduser("~/.unsloth/llama.cpp/**/llama-completion"), recursive=True) + \
       glob.glob("/root/.unsloth/llama.cpp/**/llama-completion", recursive=True)
S["llama_bins"] = bins
prompt = "The quick brown fox jumps over the lazy dog. Seven bright stars"
if bins:
    lc = bins[0]
    runs = {}
    cands = {"base_f16": (f"{E}/base/full*/*F16.gguf", None), "base_q8": (f"{E}/base/full*/*Q8_0.gguf", None),
             "trained_f16": (f"{E}/trained/full*/*F16.gguf", None), "trained_q8": (f"{E}/trained/full*/*Q8_0.gguf", None),
             "base_f16_plus_lora": (f"{E}/base/full*/*F16.gguf", f"{E}/trained/lora*/*.gguf")}
    for k, (mp, lp) in cands.items():
        mm = glob.glob(mp); ll = glob.glob(lp) if lp else [None]
        if not mm or not ll:
            runs[k] = "missing"; continue
        lora = f" --lora {ll[0]}" if ll[0] else ""
        rc, out = sh(f"{lc} -m {mm[0]}{lora} -p '{prompt}' -n 24 --temp 0 --top-k 1 -no-cnv --no-warmup -ngl 0 2>/dev/null", check=False, timeout=600)
        runs[k] = {"rc": rc, "text": out.strip()[-600:]}
    S["llama_runs"] = runs
    for tag in ("base", "trained"):
        ex = (S["export"].get(tag) or {}).get("json") or {}
        S.setdefault("greedy_pt", {})[tag] = ex.get("greedy_text")
    save()

# export diagnosis: stock CPU fp32 vs stock GPU bf16 vs Unsloth GPU vs llama.cpp; merged vs PEFT on CPU fp32
f16 = glob.glob(f"{E}/base/full*/*.F16.gguf")
if bins and f16 and os.path.isdir(f"{O}/merged_q4m16"):
    rc, out = sh(f"{PY} -u {HERE}/diag_export.py {M}/q4m_peaky {f16[0]} {bins[0]} {M}/q4m {O}/adapter_q4m16 {O}/merged_q4m16 {ART}/diag_export.json 2>&1 | grep -vE 'Warning|^W1' | tail -60",
                 env=ENV, check=False, timeout=3600)
    S["diag_export_rc"] = rc; save()
# GGUF-file training on the tiny copy: Q4_K_M from the base F16 (llama-quantize), packed and dense loads
qs = glob.glob(os.path.expanduser("~/.unsloth/llama.cpp/**/llama-quantize"), recursive=True) + \
     glob.glob("/root/.unsloth/llama.cpp/**/llama-quantize", recursive=True)
rc, out = (0, "") if args.skip_gguf_train else sh(f"{PY} -u {HERE}/export_gguf.py {M}/q4m {E}/base_np f16 2>&1 | tail -5", env=ENV, check=False, timeout=3600)
src16 = glob.glob(f"{E}/base_np/full*/*F16.gguf")
S["gguf_train_inputs"] = {"quantize": qs[:1], "f16": src16}
if qs and src16 and not args.skip_gguf_train:
    gdir = os.path.join(J, "tiny_gguf"); os.makedirs(gdir, exist_ok=True)
    sh(f"{qs[0]} {src16[0]} {gdir}/tiny-Q4_K_M.gguf Q4_K_M 2>&1 | tail -3", check=False)
    gspec = (f"gguf_dense | | --api flm --model {gdir} --gguf-file tiny-Q4_K_M.gguf --load none --hooks\n"
             f"gguf_packed | | --api flm --model {gdir} --gguf-file tiny-Q4_K_M.gguf --load none --hooks --extra '{{\"gguf_packed\": true}}'\n")
    open(f"{J}/arms_gguf.txt", "w").write(gspec)
    sh(f"{PY} -u {HERE}/run_arms.py {J}/arms_gguf.txt {O} 2>&1 | tail -20", env=ENV, check=False, timeout=3600)
collect()
save()
log("JOB DONE")
