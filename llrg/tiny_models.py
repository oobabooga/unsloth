#!/usr/bin/env python3
"""Tiny fake GGUFs (random weights, real arch graphs) for the llama.cpp regression suite.

  python scripts/llama_regress/builders/tiny_models.py \
      --graft temp/llama_regress/graft/r10 --bundle temp/llama_regress/graft/r11 \
      --out temp/llama_regress/models

* models are generated ONCE by the base arm's grafted test-llama-archs (`-o DIR -a REGEX -s SEED`),
  so every arm loads the SAME files;
* each F32 model is quantized with the base release `llama-quantize` into Q8_0, Q4_K_M, a
  UD-Q4_K_XL-like mix (Q4_K_M + --tensor-type overrides) and IQ3_XXS (imatrix from the base
  release `llama-imatrix` on a generated text);
* every GGUF is run with each bundle's llama-completion on CPU (16 greedy tokens) and the
  outputs are compared across bundles;
* the MoE flag matrix (--moe-cache-mib, --moe-cache-cpu-share, -ot exps=CPU, --n-cpu-moe, -ub/-b,
  --spec-type, --kv-resident) is run on the 64-expert MoE model with each bundle's llama-server.

Output: <out>/<tree-key>/{f32,quant,imatrix,logs}/ + manifest.json. tree-key = <tag>-<sha12 of
test-llama-archs>. Idempotent: a model whose file sha256 matches the manifest is not rebuilt; the
verification is redone only when the bundle set or the files changed. Python stdlib only; CPU only.
"""
import argparse
import hashlib
import json
import os
import random
import re
import socket
import subprocess
import sys
import time
import urllib.request

SCRIPT_VERSION = 3
# shared host: every process niced and confined to a few cores (override with LLAMA_REGRESS_CPUS)
CPUS = os.environ.get("LLAMA_REGRESS_CPUS", "0-7")
THROTTLE = ["taskset", "-c", CPUS, "nice", "-n", "19"]
DEFAULT_ARCHS = ["qwen35", "qwen35moe", "qwen4exp", "gemma4", "inkling2", "deepseek41", "deepseek2"]
# arch -> what it stands in for
ARCH_TARGETS = {
    "qwen35": "Qwen3.8-27B, Qwen3.5-9B, Qwen3.5-4B (dense hybrid; MTP = nextn layers)",
    "qwen35moe": "Qwen3.5 MoE family",
    "qwen4exp": "Qwen4-35B-A3B (GGUF general.architecture=qwen4exp)",
    "gemma4": "gemma-4-26B-A4B (moe), gemma-4-12b / gemma-4-E2B (dense)",
    "inkling2": "Inkling-2-Mini (ships as inkling2_loop; the loop variant is not saveable)",
    "deepseek41": "DeepSeek-V4.1-Flash",
    "deepseek2": "64-expert MoE (host_experts_test) for expert offload / MoE cache flags",
}
# every quant keeps ple_norm_* in f32: the release llama-quantize quantizes these 2D norm weights of
# qwen4exp (their names do not end in _norm), and the CPU backend then aborts in binary_op
# ("unsupported types: dst f32, src0 f32, src1 q8_0") in both r10 and r11
COMMON_Q = ["--tensor-type", "ple_norm=f32"]
QUANTS = [
    ("Q8_0", COMMON_Q + ["Q8_0"]),
    ("Q4_K_M", COMMON_Q + ["Q4_K_M"]),
    # UD-Q4_K_XL-like: q4_K base, attention q8_0/q6_K, ffn_down q6_K, expert up/gate q4_K, down q5_K
    ("UDQ4KXL_like", COMMON_Q + ["--tensor-type", "attn_q=q6_K", "--tensor-type", "attn_k=q8_0", "--tensor-type", "attn_v=q8_0",
                      "--tensor-type", "attn_output=q6_K", "--tensor-type", "ffn_down=q6_K",
                      "--tensor-type", "ffn_down_exps=q5_K", "--tensor-type", "ffn_down_shexp=q6_K",
                      # q8_0 output: --output-tensor-type q6_K asserts in llama-quantize on 128-col rows (no fallback)
                      "--output-tensor-type", "q8_0", "Q4_K_M"]),
    # heads that never run during imatrix collection have no importance data: keep them q8_0
    ("IQ3_XXS", COMMON_Q + ["--tensor-type", "cls\\.output=q8_0", "--tensor-type", "output_hc_down=q8_0", "IQ3_XXS"]),
]
N_PREDICT = 16
PROMPT = "tok_1 tok_2 tok_3 tok_4 tok_5 tok_6 tok_7 tok_8"


def log(msg):
    print(f"[tiny {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cpu_env():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""   # CPU only: the CUDA backend registers no device
    env.pop("LD_LIBRARY_PATH", None)
    env["OMP_NUM_THREADS"] = "4"
    env["GGML_N_THREADS"] = "4"
    return env


def run(cmd, logf, timeout=900):
    t0 = time.time()
    with open(logf, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        try:
            r = subprocess.run(THROTTLE + cmd, stdout=subprocess.PIPE, stderr=f, text=True,
                               timeout=timeout, env=cpu_env())
            rc, out = r.returncode, r.stdout
        except subprocess.TimeoutExpired:
            rc, out = "timeout", ""
        f.write(f"\n=== rc={rc} secs={time.time() - t0:.1f}\n")
    return rc, out


def resolve_release(path):
    """A graft dir (manifest.json -> release_dir) or a release dir itself."""
    path = os.path.abspath(path)
    man = os.path.join(path, "manifest.json")
    if os.path.isfile(man):
        m = json.load(open(man))
        return m["tag"], m["release_dir"]
    if os.path.isfile(os.path.join(path, "llama-completion")):
        return os.path.basename(path.rstrip("/")), path
    sys.exit(f"--bundle {path}: neither a graft dir nor a release dir with llama-completion")


def gen_text(path, n_words=6000, seed=7):
    rnd = random.Random(seed)
    words = []
    for _ in range(n_words):
        words.append(f"tok_{rnd.randrange(128)}" if rnd.random() < 0.7 else rnd.choice(
            ["the", "a", "of", "and", "to", "in", "is", "model", "test", "expert", "cache", "layer"]))
    with open(path, "w") as f:
        f.write(" ".join(words) + "\n")


def tensor_types(path):
    """Tensor type histogram straight from the GGUF header (stdlib reader)."""
    import struct
    names = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 10: "q2_K", 11: "q3_K",
             12: "q4_K", 13: "q5_K", 14: "q6_K", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 20: "iq4_nl",
             21: "iq3_s", 22: "iq2_s", 23: "iq4_xs", 30: "bf16"}
    fmt = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        def u32():
            return struct.unpack("<I", f.read(4))[0]

        def u64():
            return struct.unpack("<Q", f.read(8))[0]

        def skip(t):
            if t in fmt:
                f.read(fmt[t])
            elif t == 8:
                f.read(u64())
            elif t == 9:
                at, n = u32(), u64()
                if at in fmt:
                    f.read(fmt[at] * n)
                else:
                    for _ in range(n):
                        skip(at)
        assert f.read(4) == b"GGUF"
        u32()
        nt, nkv = u64(), u64()
        for _ in range(nkv):
            f.read(u64())
            skip(u32())
        hist = {}
        for _ in range(nt):
            f.read(u64())
            nd = u32()
            f.read(8 * nd)
            t = u32()
            u64()
            k = names.get(t, f"type{t}")
            hist[k] = hist.get(k, 0) + 1
    return hist


def completion(rel, model, logf):
    rc, out = run([os.path.join(rel, "llama-completion"), "-m", model, "-ngl", "0", "--device", "none",
                   "-n", str(N_PREDICT), "--temp", "0", "--seed", "1", "-no-cnv", "-t", "4", "-c", "512",
                   "--no-warmup", "-p", PROMPT], logf, timeout=300)
    gen = out[len(PROMPT):] if out.startswith(PROMPT) else out
    res = {"rc": rc, "out_sha": hashlib.sha256(gen.encode()).hexdigest()[:16], "out": gen[:200]}
    if rc != 0:
        m = re.search(r"GGML_ASSERT\([^\n]*|unsupported types[^\n]*|error[^\n]*", open(logf, errors="replace").read())
        res["abort"] = m.group(0)[:160] if m else None
    return res


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def server_run(rel, model, extra, logf, timeout=120):
    """Start llama-server with extra flags, one greedy /completion, stop. Returns rc/accepted/output."""
    port = free_port()
    cmd = THROTTLE + [os.path.join(rel, "llama-server"), "-m", model, "-ngl", "0", "--device", "none",
           "-c", "1024", "-np", "1", "-t", "4", "--host", "127.0.0.1", "--port", str(port), "--no-webui"] + extra
    with open(logf, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=cpu_env(), start_new_session=True)
        res = {"flags": extra, "accepted": False}
        t0 = time.time()
        try:
            while time.time() - t0 < timeout:
                if p.poll() is not None:
                    res["exit_rc"] = p.returncode
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            res["accepted"] = True
                            break
                except Exception:  # noqa: BLE001
                    time.sleep(0.3)
            if res["accepted"]:
                body = json.dumps({"prompt": PROMPT, "n_predict": N_PREDICT, "temperature": 0, "cache_prompt": False,
                                   "seed": 1}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read())
                res["out"] = d.get("content", "")[:200]
                res["out_sha"] = hashlib.sha256(d.get("content", "").encode()).hexdigest()[:16]
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {e}"
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    txt = open(logf, errors="replace").read()
    errs = [ln for ln in txt.splitlines() if re.search(r"error|invalid|unknown argument|warn", ln, re.I)]
    res["log_errors"] = errs[:6]
    # flag parsed (no CLI rejection) even when the CPU-only host cannot load with it
    res["parsed"] = not re.search(r"invalid argument|unknown argument|error while handling argument", txt)
    res["load_error"] = bool(re.search(r"exiting due to model loading error|failed to load model", txt))
    m = re.search(r"GGML_ASSERT\([^\n]*|unsupported types[^\n]*", txt)
    res["abort"] = m.group(0)[:160] if m else None
    res["log"] = logf
    return res


MOE_FLAG_SETS = [
    ("baseline", []),
    ("moe_cache_mib", ["--moe-cache-mib", "64"]),
    ("moe_cache_cpu_share", ["--moe-cache-mib", "64", "--moe-cache-cpu-share", "0.5"]),
    ("ot_exps_cpu", ["-ot", "exps=CPU"]),
    ("n_cpu_moe", ["--n-cpu-moe", "2"]),
    ("ub_b", ["-ub", "8", "-b", "32"]),
    ("spec_ngram_simple", ["--spec-type", "ngram-simple"]),
    ("spec_draft_mtp", ["--spec-type", "draft-mtp"]),
    ("kv_resident", ["--kv-resident", "256"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graft", required=True, help="base arm graft dir (test-llama-archs + manifest.json)")
    ap.add_argument("--bundle", action="append", default=[],
                    help="other arm(s): graft dir or release dir; the base graft's release is always included")
    ap.add_argument("--out", required=True)
    ap.add_argument("--archs", default=",".join(DEFAULT_ARCHS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quants", default=",".join(q for q, _ in QUANTS))
    ap.add_argument("--moe-model", default="deepseek2-moe", help="model stem for the MoE flag matrix")
    ap.add_argument("--moe-quant", default="Q4_K_M",
                    help="quant of --moe-model for the flag matrix (deepseek2-moe Q8_0 aborts on CPU in both releases)")
    ap.add_argument("--extra-moe", action="append", default=[], help="extra GGUF for the MoE flag matrix")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    t_start = time.time()

    graft = os.path.abspath(a.graft)
    base_tag, base_rel = resolve_release(graft)
    bundles = [(base_tag, base_rel)] + [resolve_release(b) for b in a.bundle]
    gen_bin = os.path.join(graft, "test-llama-archs")
    gen_sha = sha256_file(gen_bin)
    key = f"{base_tag}-{gen_sha[:12]}"
    root = os.path.join(os.path.abspath(a.out), key)
    for d in ("f32", "quant", "imatrix", "logs"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    man_path = os.path.join(root, "manifest.json")
    old = json.load(open(man_path)) if os.path.isfile(man_path) and not a.force else {}
    archs = [x for x in a.archs.split(",") if x]
    quants = [q for q in QUANTS if q[0] in a.quants.split(",")]
    tool_sha = {t: sha256_file(os.path.join(base_rel, t)) for t in ("llama-quantize", "llama-imatrix")}
    gen_key = {"v": SCRIPT_VERSION, "gen_sha": gen_sha, "archs": archs, "seed": a.seed}
    q_key = {"tool_sha": tool_sha, "quants": [list(q) for q in quants]}
    verify_key = {"bundles": [[t, sha256_file(os.path.join(r, "llama-completion")),
                               sha256_file(os.path.join(r, "llama-server"))] for t, r in bundles],
                  "n_predict": N_PREDICT, "prompt": PROMPT, "flags": MOE_FLAG_SETS}

    # keys are compared with their JSON round trip (tuples become lists)
    gen_key, q_key, verify_key = (json.loads(json.dumps(k)) for k in (gen_key, q_key, verify_key))

    def files_ok(entries):
        return entries and all(os.path.isfile(e["path"]) and sha256_file(e["path"]) == e["sha256"] for e in entries)

    # ---- 1. generate F32 models once (base arm) -----------------------------------------
    models = old.get("models", []) if old.get("gen_key") == gen_key else []
    base_models = [m for m in models if m["quant"] == "F32"]
    if not files_ok(base_models):
        log("generating models with " + gen_bin)
        fdir = os.path.join(root, "f32")
        for fn in os.listdir(fdir):
            os.remove(os.path.join(fdir, fn))
        regex = "^(" + "|".join(re.escape(x) for x in archs) + ")$"
        rc, _ = run([gen_bin, "-o", fdir, "-a", regex, "-s", str(a.seed)], os.path.join(root, "logs", "generate.log"))
        if rc != 0:
            sys.exit(f"test-llama-archs -o failed rc={rc}; see {root}/logs/generate.log")
        base_models = []
        for fn in sorted(os.listdir(fdir)):
            if fn.endswith(".gguf"):
                p = os.path.join(fdir, fn)
                stem = fn[:-5]
                base_models.append({"name": stem, "arch": stem.rsplit("-", 1)[0], "variant": stem.rsplit("-", 1)[1],
                                    "quant": "F32", "path": p, "sha256": sha256_file(p), "bytes": os.path.getsize(p),
                                    "source": f"test-llama-archs -o -a '{regex}' -s {a.seed} ({base_tag}, sha {gen_sha[:12]})",
                                    "tensor_types": tensor_types(p)})
        models = []
    gen_missing = [x for x in archs if not any(m["arch"] == x for m in base_models)]

    # ---- 2. quantize ------------------------------------------------------------------------
    text = os.path.join(root, "imatrix", "calib.txt")
    if not os.path.isfile(text):
        gen_text(text)
    out_models = list(base_models)
    prev_q = {m["name"] + "|" + m["quant"]: m for m in models if m["quant"] != "F32"} if old.get("q_key") == q_key else {}
    for bm in base_models:
        imat = None
        for qname, qargs in quants:
            dst = os.path.join(root, "quant", f"{bm['name']}-{qname}.gguf")
            pk = bm["name"] + "|" + qname
            if pk in prev_q and prev_q[pk].get("src_sha256") == bm["sha256"] and files_ok([prev_q[pk]]):
                out_models.append(prev_q[pk])
                continue
            entry = {"name": bm["name"], "arch": bm["arch"], "variant": bm["variant"], "quant": qname, "path": dst,
                     "src_sha256": bm["sha256"], "quantize_args": qargs}
            extra = []
            if qname == "IQ3_XXS":
                imat = os.path.join(root, "imatrix", f"{bm['name']}.imatrix.gguf")
                rc, _ = run([os.path.join(base_rel, "llama-imatrix"), "-m", bm["path"], "-f", text, "-o", imat,
                             "-c", "128", "--chunks", "16", "-ngl", "0", "--device", "none", "-t", "4"],
                            os.path.join(root, "logs", f"imatrix_{bm['name']}.log"))
                if rc == 0 and os.path.isfile(imat):
                    extra = ["--imatrix", imat]
                    entry["imatrix"] = {"path": imat, "how": "release llama-imatrix, 16 chunks x 128 tok of calib.txt"}
                else:
                    entry["imatrix"] = {"failed_rc": rc, "how": "quantized without imatrix"}
            qlog = os.path.join(root, "logs", f"quantize_{bm['name']}-{qname}.log")
            rc, _ = run([os.path.join(base_rel, "llama-quantize")] + extra + qargs[:-1] + [bm["path"], dst, qargs[-1], "4"],
                        qlog)
            entry["quantize_rc"] = rc
            qtxt = open(qlog, errors="replace").read()
            fb = {}
            for t in re.findall(r"falling back to\s+(\S+)", qtxt):
                fb[t] = fb.get(t, 0) + 1
            entry["fallbacks"] = fb   # target type -> number of tensors whose rows did not fit the requested block
            if rc == 0 and os.path.isfile(dst):
                entry.update({"sha256": sha256_file(dst), "bytes": os.path.getsize(dst), "tensor_types": tensor_types(dst),
                              "source": f"{base_tag} llama-quantize {' '.join(qargs)}"})
            else:
                entry["error"] = qtxt.strip().splitlines()[-3:]
                entry["sha256"] = None
                if os.path.exists(dst):
                    os.remove(dst)
            out_models.append(entry)

    # ---- 3. verify: every GGUF x every bundle, greedy CPU tokens --------------------------
    prev_v = {m["path"]: m.get("verify") for m in old.get("models", [])} if old.get("verify_key") == verify_key else {}
    prev_sha = {m["path"]: m.get("sha256") for m in old.get("models", [])}
    for m in out_models:
        if not m.get("sha256"):
            continue
        if prev_v.get(m["path"]) and prev_sha.get(m["path"]) == m["sha256"]:
            m["verify"] = prev_v[m["path"]]
            continue
        v = {}
        for tag, rel in bundles:
            v[tag] = completion(rel, m["path"], os.path.join(root, "logs", f"run_{tag}_{os.path.basename(m['path'])}.log"))
        tags = [t for t, _ in bundles]
        v["loads_all"] = all(v[t]["rc"] == 0 for t in tags)
        v["equal_all"] = v["loads_all"] and len({v[t]["out_sha"] for t in tags}) == 1
        m["verify"] = v
        log(f"verify {os.path.basename(m['path'])}: " + " ".join(f"{t}=rc{v[t]['rc']}" for t in tags)
            + f" equal={v['equal_all']}")

    # ---- 4. MoE flag matrix ---------------------------------------------------------------
    moe = old.get("moe_flags") if old.get("verify_key") == verify_key and old.get("moe_key") == [a.moe_model, a.moe_quant, a.extra_moe] else None
    moe_models = [m for m in out_models if m["name"] == a.moe_model and m["quant"] == a.moe_quant and m.get("sha256")]
    moe_paths = [m["path"] for m in moe_models] + [os.path.abspath(x) for x in a.extra_moe]
    if moe is None or any(r.get("model_sha256") != (sha256_file(r["model"]) if os.path.isfile(r["model"]) else None)
                          for r in moe):
        moe = []
        for mp in moe_paths:
            msha = sha256_file(mp)
            for tag, rel in bundles:
                for fname, flags in MOE_FLAG_SETS:
                    lg = os.path.join(root, "logs", f"moe_{tag}_{os.path.basename(mp)}_{fname}.log")
                    r = server_run(rel, mp, flags, lg)
                    r.update({"bundle": tag, "model": mp, "model_sha256": msha, "set": fname})
                    moe.append(r)
                    log(f"moe {tag} {os.path.basename(mp)} {fname}: accepted={r['accepted']} out={r.get('out_sha')}")
    # flag listed in the bundle's llama-server --help (recomputed every run, cheap)
    rels = dict(bundles)
    helps = {}
    for tag, rel in bundles:
        helpf = os.path.join(root, "logs", f"server_help_{tag}.txt")
        if not os.path.isfile(helpf):
            _, htxt = run([os.path.join(rel, "llama-server"), "--help"], helpf + ".log")
            with open(helpf, "w") as hf:   # help goes to stdout or stderr depending on the binary
                hf.write(htxt + open(helpf + ".log", errors="replace").read())
        helps[tag] = open(helpf, errors="replace").read()
    for r in moe or []:
        if r["bundle"] in rels:
            r["in_help"] = all(re.search(r"(^|[\s,])" + re.escape(f) + r"\b", helps[r["bundle"]], re.M)
                               for f in r["flags"] if f.startswith("-"))
    if moe:
        # same-bundle equality with the baseline
        for r in moe:
            b = next((x for x in moe if x["bundle"] == r["bundle"] and x["model"] == r["model"] and x["set"] == "baseline"), None)
            r["equals_baseline"] = bool(b and r.get("out_sha") and r.get("out_sha") == b.get("out_sha"))

    total = sum(m.get("bytes", 0) for m in out_models)
    man = {"tree_key": key, "script_version": SCRIPT_VERSION, "gen_key": gen_key, "q_key": q_key,
           "verify_key": verify_key, "moe_key": [a.moe_model, a.moe_quant, a.extra_moe],
           "base": {"tag": base_tag, "release_dir": base_rel, "generator": gen_bin, "generator_sha256": gen_sha},
           "bundles": [{"tag": t, "release_dir": r} for t, r in bundles],
           "archs_requested": archs, "arch_targets": ARCH_TARGETS, "archs_not_generated": gen_missing,
           "models": out_models, "moe_flags": moe, "total_bytes": total,
           "secs_last_run": round(time.time() - t_start, 1),
           "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(man_path, "w") as f:
        json.dump(man, f, indent=1)
    log(f"wrote {man_path}: {len(out_models)} models, {total / 2**20:.1f} MiB, {man['secs_last_run']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
