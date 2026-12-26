"""Windows with a graphics card: 4-bit, 8-bit, GRPO, save + merge + GGUF export, and going on from checkpoints of the bitsandbytes package.
Tree of main: with the package. Tree of the branch: the package writes the checkpoints, is seen to stay unused, then it is removed for all the rest.
python flows.py [big]   (big: also vision, embeddings, MoE and Qwen3-1.7B; results in TESTQ_OUT)"""
import importlib.util, json, os, shutil, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.abspath(os.environ.get("TESTQ_OUT") or "flow_out"); os.makedirs(O, exist_ok = True); BAD = []; BIG = "big" in sys.argv; T00 = time.time()
LOG = open(os.path.join(O, "lines.txt"), "w", encoding = "utf-8")
def say(*a): s = " ".join(map(str, a)); print(s[:2500], flush = True); LOG.write(s + "\n"); LOG.flush()
core = os.path.dirname(importlib.util.find_spec("unsloth").origin); HEAD = "_windows_default" in open(os.path.join(core, "bnb_shim", "__init__.py"), encoding = "utf-8").read()
base = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB") and k != "UNSLOTH_LOAD_IN_8BIT_AUTO"}; base.update(PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8")
def pip(*a): p = subprocess.run([sys.executable, "-m", "pip", *a], capture_output = True, text = True, encoding = "utf-8", errors = "replace"); return p.returncode, (p.stdout + p.stderr)[-300:].strip()
def ask(code, **env): p = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, encoding = "utf-8", errors = "replace", cwd = O, env = {**base, **env}); return (p.stdout + p.stderr).strip()[-600:]
def has(): return "bitsandbytes" in ask("import importlib.machinery as m; s = m.PathFinder.find_spec('bitsandbytes'); print(s and s.origin)")
def run(name, scenario, arm, *extra, limit = 900):
    f = os.path.join(O, name + ".json"); t0 = time.time(); e = {**base, "UNSLOTH_COMPILE_LOCATION": os.path.join(O, "cc", name), **({"UNSLOTH_BNB_SHIM": "0"} if arm == "real" else {}),
        **({"BNB_ROCM_VERSION": "72", "UNSLOTH_BNB_ROCM_VERSION_SOURCE": "sitecustomize"} if HEAD else {})}   # what sitecustomize.py of an older installation still sets
    if os.path.exists(f): os.remove(f)
    try: p = subprocess.run([sys.executable, os.path.join(H, "arm.py"), scenario, arm, f, *extra], env = e, cwd = O, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = limit); rc, said = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as x: rc, said = -9, f"over {limit} s " + str((x.stdout or b"")[-800:])
    open(os.path.join(O, name + ".log"), "w", encoding = "utf-8").write(said[-60000:])
    r = json.load(open(f, encoding = "utf-8")) if os.path.exists(f) else {}; t = r.get("train") or {}; L = t.get("losses") or []
    ok = r.get("ok") is True and (arm == "real") == (not r.get("shim")); BAD.extend([] if ok else [name])   # a crash of torch while Python closes comes after "ok"
    say("==", "HEAD" if HEAD else "MAIN", name, "OK" if ok else "FAILED", "rc", rc, f"{time.time() - t0:.0f}s", "s/step", t.get("sec_per_step"), "peak", t.get("peak_gb"), "losses", L[:1], L[-1:], "eval", r.get("eval_after"), "reload", r.get("reload_lora_rel"), r.get("reload_rel"), "other", r.get("other_rel"),
        "merged", r.get("merged_eval"), r.get("merged_rel"), "gguf", r.get("gguf"), "optimizer", t.get("optimizer"), "stand-in", r.get("shim"), "layers", (r.get("loads") or [{}])[0].get("kinds"), "" if ok else str(r.get("error")) + str(r.get("VOID", "")) + said[-1800:])
    return r
S = "model=unsloth/Qwen3-0.6B"; Q = "model=unsloth/Qwen3-1.7B" if BIG else S; G = "model=unsloth/Qwen3-0.6B-unsloth-bnb-4bit"; C = "model=unsloth/SmolLM2-135M-Instruct"
say("TREE", "HEAD" if HEAD else "MAIN", core, "package there:", has(), sys.version.split()[0]); arm = "win" if HEAD else "real"
if not has(): say("pip install bitsandbytes", *pip("install", "--no-deps", "bitsandbytes==0.51.0"))
say("PACKAGE", ask("import importlib.metadata as m; print(m.version('bitsandbytes'))"))
if HEAD:
    run("optim_package", "optim", "real", S); run("int8_package", "ckpt8", "real", C)
    say("UPDATED installation, the package still there:", ask("import unsloth, bitsandbytes as b; print('STAND-IN', b.__unsloth_shim__, b.__file__)"))
    run("updated_4bit", "sft", "win", S, "steps=6", "save=0")
    say("PACKAGE TAKES OVER with UNSLOTH_BNB_SHIM=0:", ask("import unsloth, bitsandbytes as b; print('STAND-IN', getattr(b, '__unsloth_shim__', False), b.__file__)", UNSLOTH_BNB_SHIM = "0"))
    say("pip uninstall bitsandbytes", *pip("uninstall", "-y", "bitsandbytes")); say("GONE:", ask("import bitsandbytes")[-120:])
    if has(): BAD.append("package not removed")
run("sft4", "sft", arm, Q, "bits=4", "steps=20", "save=1", "gguf=q8_0"); run("sft8", "sft", arm, Q, "bits=8", "steps=20", "save=1"); run("grpo", "grpo", arm, G, "steps=6")
if HEAD: run("optim_resume", "optim", "win", S, f"resume={O}/work/optim_package/opt/checkpoint-6"); run("int8_reads_package", "ckpt8", "win", C, f"other={O}/work/int8_package/int8")
if BIG:
    run("vision4", "vision", arm, "model=unsloth/Qwen2-VL-2B-Instruct", "bits=4"); run("embed4", "embed", arm, "model=unsloth/Qwen3-Embedding-0.6B", "bits=4", "targets=q_proj,k_proj,v_proj,o_proj")
    for o in ("lion_8bit", "ademamix_8bit"): run("optim_" + o, "optim", arm, S, "optim=" + o)
if HEAD:
    a, b = (json.load(open(f"{O}/{n}.json", encoding = "utf-8")).get("train", {}).get("losses", []) if os.path.exists(f"{O}/{n}.json") else [] for n in ("optim_package", "optim_resume"))
    say("RESUME from the package's checkpoint: steps 7 to 12 package", a[6:], "ours", b[-6:]); BAD += [] if len(a) == 12 and len(b) >= 6 and abs(a[-1] - b[-1]) < 0.02 else ["resume differs"]
    say("pip install bitsandbytes again", *pip("install", "--no-deps", "bitsandbytes==0.51.0"))
for d in ("work", "cc"): shutil.rmtree(os.path.join(O, d), ignore_errors = True)
for f in os.listdir(O):
    if f.endswith(".pt"): os.remove(os.path.join(O, f))
say("FAILED", BAD, f"{(time.time() - T00) / 60:.1f} min"); sys.exit(bool(BAD))
