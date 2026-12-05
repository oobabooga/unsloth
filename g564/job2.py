"""G564 rerun: zoo PR #3319 (head 882d126c2, gfx1151 Linux "many" -> Triton) vs its merge base 1e03a56b4 on the real
Qwen3.8-Flash-Next UD-IQ1_S packed LoRA, warm: GGUF read into page cache + one untimed warm-up arm first, then
interleaved B1 H1 B2 H2 B3 (each its own process, same box). Kernel correctness probe on base and head.
Writes artifacts/*.json and g564b_summary.json."""
import argparse, glob, hashlib, json, os, shutil, statistics as st, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--u-sha", required=True)
ap.add_argument("--z-base", required=True)
ap.add_argument("--z-head", required=True)
ap.add_argument("--repo", default="unsloth/Qwen3.8-Flash-Next-GGUF")
ap.add_argument("--quant", default="UD-IQ1_S")
ap.add_argument("--steps", type=int, default=16)
args = ap.parse_args()
J = os.path.abspath(os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
G558 = os.path.join(os.path.dirname(HERE), "g558")
PY = sys.executable
T0 = time.time()
ART = os.path.join(J, "artifacts"); os.makedirs(ART, exist_ok=True)
S = {"args": vars(args), "arms": {}, "kprobe": {}}
MU = "unsloth_zoo/temporary_patches/moe_utils.py"


def log(*a):
    print(f"[job {time.time() - T0:6.0f}s]", *a, flush=True)


def save():
    json.dump(S, open(os.path.join(ART, "g564b_summary.json"), "w"), indent=1, default=str)


def sh(cmd, check=True, env=None, timeout=None):
    log("+", cmd[:400])
    p = subprocess.Popen(cmd, shell=True, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    buf, t = [], time.time()
    killer = threading.Timer(timeout, p.kill) if timeout else None
    if killer: killer.start()
    for line in p.stdout:
        print(line, end="", flush=True); buf.append(line)
    p.wait()
    if killer: killer.cancel()
    log(f"  rc={p.returncode} ({time.time() - t:.0f}s)")
    if check and p.returncode:
        S.setdefault("errors", []).append(f"{cmd[:300]}: rc={p.returncode}"); save()
        raise SystemExit(f"FAILED: {cmd[:300]}")
    return p.returncode, "".join(buf)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


sh(f"git clone -q https://github.com/unslothai/unsloth u && git -C u checkout -q {args.u_sha} && git -C u log -1 --format='%H %s'")
sh("git clone -q https://github.com/unslothai/unsloth-zoo zb && git -C zb fetch -q origin rocm-gfx1151-many-triton")
sh(f"git -C zb checkout -q {args.z_base} && git clone -q zb zh && git -C zh checkout -q {args.z_head} && git -C zh log -1 --format='%H %s'")
sh(f"git -C zh diff --stat {args.z_base} {args.z_head}")
sh(f"{PY} -m pip install -q --no-deps --force-reinstall --no-cache-dir ./zb ./u 2>&1 | tail -2", check=False)
S["fingerprints"] = {"zb": sha(f"{J}/zb/{MU}"), "zh": sha(f"{J}/zh/{MU}")}
assert S["fingerprints"]["zb"] != S["fingerprints"]["zh"], "head tree equals base"
save()

t = time.time()
rc, out = sh(f"{PY} -c \"import os; os.environ.setdefault('HF_XET_HIGH_PERFORMANCE','1'); from huggingface_hub import snapshot_download; "
             f"p = snapshot_download('{args.repo}', allow_patterns=['{args.quant}/*']); print('SNAP', p)\"")
snap = [l.split(' ', 1)[1].strip() for l in out.splitlines() if l.startswith("SNAP ")][0]
DATA = os.path.join(J, "rows.jsonl")
sh(f"{PY} -c \"import json; from datasets import load_dataset; d = load_dataset('mlabonne/FineTome-100k', split='train[:300]'); "
   f"f = open('{DATA}', 'w'); [f.write(json.dumps({{'conversations': r['conversations']}}) + chr(10)) for r in d]; f.close(); print('rows', len(d))\"")
shards = sorted(glob.glob(os.path.join(snap, args.quant, "*.gguf")))
GGUF = f"{args.quant}/" + os.path.basename(shards[0])
S["download_s"] = round(time.time() - t)
# Page cache warm: read every shard (follow the snapshot symlinks) before anything is timed.
t = time.time()
sh("cat " + " ".join(f"'{os.path.realpath(s)}'" for s in shards) + " > /dev/null; free -g")
S["prewarm_cat_s"] = round(time.time() - t); save()


def env_for(ztree, tag, extra=None):
    e = dict(os.environ, PYTHONPATH=f"{J}/u:{J}/{ztree}", UNSLOTH_DISABLE_AUTO_UPDATES="1",
             UNSLOTH_COMPILE_LOCATION=f"{J}/cc_{tag}")
    e.update(extra or {})
    return e


def kprobe(tag, ztree, extra=None):
    out = f"{ART}/kprobe_{tag}.json"
    sh(f"{PY} -u {HERE}/kprobe.py --out {out} --shapes '512,2560,1280,20480;512,1280,2560,20480;128,2048,1536,32768;128,768,2048,32768'",
       env=env_for(ztree, "kp_" + tag, extra), check=False, timeout=1800)
    try:
        S["kprobe"][tag] = json.load(open(out))
    except Exception as e:
        S["kprobe"][tag] = {"error": repr(e)}
    save()


def gguf_arm(tag, ztree, steps=None):
    out = os.path.join(J, "runs", tag); shutil.rmtree(out, ignore_errors=True)
    rc, txt = sh(f"{PY} -u -W ignore {G558}/arm.py --name {tag} --mode packed --repo {args.repo} --gguf-file {GGUF} --data {DATA} "
                 f"--out {out} --steps {steps or args.steps} --optim adamw_torch --no-export --no-save --no-gen",
                 env=env_for(ztree, tag), check=False, timeout=4800)
    try:
        r = json.load(open(os.path.join(out, "result.json")))
    except Exception as e:
        r = {"status": "NO_RESULT", "error": repr(e)}
    if r.get("status") != "OK":
        r["log_tail"] = txt[-4000:]
    r["rc"], r["tree"], r["tree_sha"] = rc, ztree, sha(f"{J}/{ztree}/{MU}")
    S["arms"][tag] = r
    json.dump(r, open(os.path.join(ART, f"{tag}.json"), "w"), indent=1, default=str); save()
    log("ARM", tag, r.get("status"), "median", r.get("step_median_s"), "losses", (r.get("losses") or [])[:8])
    return r


kprobe("base", "zb")
kprobe("head", "zh")
gguf_arm("W_warmup", "zb", steps=4)  # untimed: loads the model once more, fills Triton / compile caches
for tag, tree in (("B1", "zb"), ("H1", "zh"), ("B2", "zb"), ("H2", "zh"), ("B3", "zb")):
    gguf_arm(tag, tree)


def steps(tag):
    return (S["arms"][tag].get("step_s") or [])[1:]


try:
    B = [steps(t) for t in ("B1", "B2", "B3")]
    H = [steps(t) for t in ("H1", "H2")]
    n = min(len(x) for x in B + H)
    base = [st.mean(x[i] for x in B) for i in range(n)]
    head = [st.mean(x[i] for x in H) for i in range(n)]
    bmeans = [st.mean(x[:n]) for x in B]
    hmeans = [st.mean(x[:n]) for x in H]
    d = [h - b for h, b in zip(head, base)]
    S["decision"] = {
        "base_means": bmeans, "head_means": hmeans,
        "base_spread": (max(bmeans) - min(bmeans)) / st.mean(bmeans),
        "gain": -st.mean(d) / st.mean(base), "paired_diff_s": st.mean(d), "paired_se_s": st.stdev(d) / n ** 0.5,
        "final_loss": {t: (S["arms"][t].get("losses") or [None])[-1] for t in ("B1", "B2", "B3", "H1", "H2")},
    }
except Exception as e:
    S["decision"] = {"error": repr(e)}
S["wall_s"] = round(time.time() - T0); save()
print("G564B_SUMMARY", json.dumps({"decision": S["decision"], "kprobe": {k: {"all_ok": v.get("all_ok"), "policy": v.get("policy"), "error": v.get("error")}
                                                                           for k, v in S["kprobe"].items()}}, default=str), flush=True)
