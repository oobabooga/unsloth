"""G565a cloud job: real unsloth/Qwen4-35B-A3B LoRA through Unsloth (head trees: unsloth + G565a diff, zoo #3292 merged
with #3293), transformers 5.26.0. Arms run sequentially in fresh processes; adapter reload in a fresh process.
Writes artifacts/summary_real.json."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--u-sha", required=True)
ap.add_argument("--z-sha", required=True)
ap.add_argument("--repo", default="unsloth/Qwen4-35B-A3B")
ap.add_argument("--arms", default="text4,vision4,text16,studio")
ap.add_argument("--text-steps", type=int, default=30)
ap.add_argument("--skip-install", action="store_true", help="the stack (torch, transformers, trl, ...) is installed")
ap.add_argument("--optim", default="adamw_8bit")
ap.add_argument("--studio-tree", default="head")
args = ap.parse_args()
J = os.path.abspath(os.getcwd()); HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
ART = os.path.join(J, "artifacts"); os.makedirs(ART, exist_ok=True)
T0 = time.time(); S = {"args": vars(args), "arms": {}, "reloads": {}}
ARMS = args.arms.split(",")


def log(*a):
    print(f"[job {time.time() - T0:6.0f}s]", *a, flush=True)


def save():
    json.dump(S, open(os.path.join(ART, "summary_real.json"), "w"), indent=1, default=str)


def sh(cmd, env=None, check=True, timeout=None):
    log("+", cmd[:300])
    p = subprocess.Popen(cmd, shell=True, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    buf = []
    t = time.time()
    for line in p.stdout:
        print(line, end="", flush=True); buf.append(line)
        if timeout and time.time() - t > timeout:
            p.kill(); buf.append("TIMEOUT\n"); break
    p.wait()
    out, rc = "".join(buf), p.returncode
    log(f"  rc={rc} ({time.time() - t:.0f}s)")
    if check and rc:
        S.setdefault("errors", []).append(cmd[:200]); save(); raise SystemExit(f"FAILED {cmd[:200]}")
    return rc, out


sh(f"git clone -q https://github.com/unslothai/unsloth u_base && git -C u_base checkout -q {args.u_sha}")
sh(f"git clone -q https://github.com/unslothai/unsloth-zoo z_base && git -C z_base checkout -q {args.z_sha}")
sh("cp -r u_base u_head && cp -r z_base z_head")
for tree, diff in (("u_head", "unsloth_head.diff"), ("z_head", "zoo_head.diff")):
    if os.path.getsize(f"{HERE}/{diff}"):
        sh(f"git -C {tree} apply {HERE}/{diff} && git -C {tree} diff --stat")
if not args.skip_install:
    sh(f"{PY} -m pip install -q 'transformers==5.26.0' 'trl==1.19.0' 'peft>=0.18' accelerate bitsandbytes datasets xgrammar "
       "sentencepiece protobuf hf_transfer hf_xet tiktoken pillow msgspec cut_cross_entropy torchao einops psutil requests 2>&1 | tail -3")
sh(f"{PY} -m pip install -q --no-deps --force-reinstall --no-cache-dir ./z_head ./u_head 2>&1 | tail -2")
sh(f"{PY} -c 'import torch, transformers, trl, peft; print(torch.__version__, transformers.__version__, trl.__version__, peft.__version__, torch.cuda.get_device_name())'")
sh("df -h / . | tail -2; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)
t = time.time()
rc, out = sh(f"HF_XET_HIGH_PERFORMANCE=1 {PY} -c \"from huggingface_hub import snapshot_download; "
             f"print('SNAP', snapshot_download('{args.repo}'))\"", timeout=5400)
SNAP = [l.split(" ", 1)[1].strip() for l in out.splitlines() if l.startswith("SNAP ")][0]
S["download_s"] = round(time.time() - t); save()
sh(f"du -sh {SNAP}/ -L; df -h / . | tail -2", check=False)


def sha(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    except Exception:
        return None


S["tree_sha"] = {"qwen4_exp.py": sha(f"{J}/z_head/unsloth_zoo/temporary_patches/qwen4_exp.py"),
                 "vision.py": sha(f"{J}/u_head/unsloth/models/vision.py")}
save()


def env_for(tag, extra=None, tree="head"):
    e = dict(os.environ, PYTHONPATH=f"{J}/u_{tree}:{J}/z_{tree}", UNSLOTH_DISABLE_AUTO_UPDATES="1",
             UNSLOTH_COMPILE_LOCATION=f"{J}/cc_{tag}", HF_HUB_OFFLINE="0")
    e.update(extra or {})
    return e


def arm(tag, api, task, load, flags, extra=None, reload=True, timeout=7200, tree="head"):
    out = os.path.join(J, "runs", tag); shutil.rmtree(out, ignore_errors=True)
    rc, txt = sh(f"{PY} -u -W ignore {HERE}/arm.py --name {tag} --model {args.repo} --api {api} --task {task} --load {load} "
                 f"--out {out} {flags}", env=env_for(tag, extra, tree), check=False, timeout=timeout)
    try:
        r = json.load(open(os.path.join(out, "result.json")))
    except Exception as e:
        r = {"status": "NO_RESULT", "error": repr(e)}
    if r.get("status") != "OK":
        r["log_tail"] = txt[-6000:]
    r["rc"] = rc
    S["arms"][tag] = r; save()
    json.dump(r, open(os.path.join(ART, f"{tag}.json"), "w"), indent=1, default=str)
    log("ARM", tag, r.get("status"), "train", json.dumps(r.get("train"))[:600], "mem", json.dumps(r.get("mem"))[:600])
    ad = os.path.join(out, "adapter")
    if reload and os.path.isdir(ad) and os.path.exists(os.path.join(out, "ref.pt")):
        ro = os.path.join(ART, f"reload_{tag}.json")
        sh(f"{PY} -u -W ignore {HERE}/reload.py {api} {ad} {out}/ref.pt {ro} {load}", env=env_for(tag + "_rl", extra),
           check=False, timeout=3600)
        try:
            S["reloads"][tag] = json.load(open(ro))
        except Exception as e:
            S["reloads"][tag] = {"status": "NO_RESULT", "error": repr(e)}
        save()
    shutil.rmtree(os.path.join(out, "trainer"), ignore_errors=True)


if "text4" in ARMS:
    arm("real_fm_text_4bit", "fm", "text", "4bit",
        f"--data finetome --rows 300 --steps {args.text_steps} --seq 2048 --r 16 --bs 1 --ga 4 --gguf --optim {args.optim}")
if "base_text4" in ARMS:
    arm("base_fm_text_4bit_ga4", "fm", "text", "4bit",
        f"--data finetome --rows 300 --steps 3 --seq 2048 --r 16 --bs 1 --ga 4 --optim {args.optim} --no-save", reload=False,
        tree="base")
if "base_pad" in ARMS:
    arm("base_fm_text_4bit_ga4_pad2048", "fm", "text", "4bit",
        f"--data finetome --rows 300 --steps 3 --seq 2048 --r 16 --bs 1 --ga 4 --optim {args.optim} --no-save --pad-to 2048",
        reload=False, tree="base")
for key, env in (("base_nocg", {"UNSLOTH_BLOCK_CUDAGRAPHS": "0"}), ("base_noblock", {"UNSLOTH_BLOCK_COMPILE": "0"}),
                 ("base_again", {})):
    if key in ARMS:
        arm(f"base_fm_text_4bit_ga4_{key}", "fm", "text", "4bit",
            f"--data finetome --rows 300 --steps 3 --seq 2048 --r 16 --bs 1 --ga 4 --optim {args.optim} --no-save",
            extra=env, reload=False, tree="base")
if "vision4" in ARMS:
    arm("real_fvm_vision_4bit", "fvm", "vision", "4bit", f"--data latex_ocr --rows 80 --steps 10 --seq 2048 --r 16 --bs 1 --ga 4 --optim {args.optim}",
        reload=False)
if "text16" in ARMS:
    arm("real_fm_text_16bit", "fm", "text", "16bit", f"--data finetome --rows 200 --steps 10 --seq 2048 --r 16 --bs 1 --ga 4 --optim {args.optim}",
        reload=False)
STUDIO_ARMS = [(k, env) for k, env in (("studio", {}), ("studio_noblock", {"UNSLOTH_BLOCK_COMPILE": "0"}),
                                       ("studio_nocg", {"UNSLOTH_BLOCK_CUDAGRAPHS": "0"})) if k in ARMS]
if STUDIO_ARMS:
    rows = os.path.join(J, "rows.jsonl")
    sh(f"{PY} -c \"import json; from datasets import load_dataset; d = load_dataset('mlabonne/FineTome-100k', split='train[:200]'); "
       f"f = open('{rows}', 'w'); [f.write(json.dumps({{'conversations': r['conversations']}}) + chr(10)) for r in d]; f.close()\"")
    sh(f"{PY} -m pip install -q -r u_head/studio/backend/requirements/studio.txt 2>&1 | tail -3", check=False)
    sh(f"{PY} -m pip install -q 'transformers==5.26.0' 'trl==1.19.0' 2>&1 | tail -2", check=False)
for key, senv in STUDIO_ARMS:
    e = env_for(key, {"UNSLOTH_STUDIO_HOME": f"{J}/studio_home_{key}", **senv}, tree=args.studio_tree)
    rc, txt = sh(f"{PY} -u -W ignore {HERE}/studio_arm.py --backend-dir {J}/u_{args.studio_tree}/studio/backend --model {args.repo} "
                 f"--data {rows} --out {ART}/real_{key}.json --steps 6 --seq 2048", env=e, check=False, timeout=5400)
    try:
        S["arms"][f"real_{key}"] = json.load(open(f"{ART}/real_{key}.json"))
    except Exception as ex:
        S["arms"][f"real_{key}"] = {"status": "NO_RESULT", "error": repr(ex), "tail": txt[-4000:]}
    save()
log("SUMMARY", json.dumps({k: {"status": v.get("status"), "losses": (v.get("train") or {}).get("losses") or v.get("losses"),
                               "step_med": (v.get("train") or {}).get("step_median_s"),
                               "failed": [p for p, x in (v.get("phases") or {}).items() if not x.get("ok")]}
                           for k, v in S["arms"].items()}))
log("RELOADS", json.dumps({k: {x: v.get(x) for x in ("status", "max_abs_diff", "argmax_equal", "is_peft", "error")}
                           for k, v in S["reloads"].items()}))
save()
