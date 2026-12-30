#!/usr/bin/env python3
"""k1290.py WORK: Qwen4 UD-Q4_K_XL on gfx1151, Linux. Mean KLD of four launches (16-bit and 8-bit K/V, each with and without the seven ROCm prompt switches) against two references that use none of our prompt kernels:
  cpu = ggml-org b13810 on the processor, K/V in 32 bit; vk = ggml-org b13810 with Vulkan, 16 bit. Micro-batch 2,048 everywhere; one arm with 1,024 for scale. Accuracy only, no timing. No token."""
import json, os, re, statistics as st, subprocess, sys, tarfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import xe
W = os.path.abspath(sys.argv[1]); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); CH = int(os.environ.get("K_CHUNKS", "10")); MORE = ("GGML_HIP_PROMPT_GFX11", "GGML_HIP_GDN_CHUNK16", "GGML_HIP_LI_WMMA", "GGML_HIP_MM_F32_WMMA", "GGML_HIP_HC_UPMIX", "GGML_HIP_MOE_FFN_WMMA", "GGML_HIP_FA_256_GROUP")
BASE = dict(ROCR_VISIBLE_DEVICES="0", GGML_HIP_HC_PROMPT_FUSE="1", GGML_HIP_STEP_FUSE="1", LLAMA_RS_PENDING_FIRST="1", GGML_CUDA_GET_ROWS_JOIN="1", GGML_CUDA_INPUT_BATCH="1", GGML_CUDA_MOE_REDUCE_COL_GRID="1"); ON = dict(BASE, **{k: "1" for k in MORE})   # Studio's launches of 12-30 (run 52736524049, plan.json)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def need(k):
    u, s = xe.ASSETS["linux"][k]; z = os.path.join(W, "dl", os.path.basename(u)); log(xe.fetch(u, z, s)); d = os.path.join(W, "bins", k)
    if not os.path.isdir(d): tarfile.open(z).extractall(d)
    p = next(os.path.join(r, "llama-perplexity") for r, _, f in os.walk(d) if "llama-perplexity" in f); return p
def main():
    B = {k: need(k) for k in ("u", "mv")}; sha = json.load(open(os.path.join(HERE, "model_sha.json"))); m = []
    for n in (1, 2):
        f = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf" % n; s = {1: "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce", 2: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"}[n]; d = os.path.join(W, "m", os.path.basename(f)); log(xe.fetch(xe.hf(xe.Q4, xe.NEW, f), d, s)); m.append(d)
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8")); t = os.path.join(W, "text.txt"); open(t, "w", encoding="utf-8").write("\n\n".join([r["d16k"] for r in P["rounds"]] + [r["pp8k"] for r in P["rounds"]])); ref = os.path.join(W, "ref.bin"); out = {}
    def go(name, b, env, x, tmo=3600):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(env); e["LD_LIBRARY_PATH"] = os.path.dirname(B[b]) + ":" + e.get("LD_LIBRARY_PATH", ""); t0 = time.time()
        r = subprocess.run([B[b], "-m", m[0], "-f", t, "-c", "8192", "-b", "8192", "--chunks", str(CH), "--threads", "16", "--fit", "off"] + x, env=e, capture_output=True, text=True, errors="replace", timeout=tmo); s = r.stdout + r.stderr; open(os.path.join(O, name + ".log"), "w").write(s)
        c = [float(z.group(3)) for z in re.finditer(r"^\s*(\d+)\s+([\d.]+) ±\s+[\d.]+\s+-?[\d.]+ ±\s+[\d.]+\s+(-?[\d.]+) ±", s, re.M)]; g = lambda p: (re.findall(p, s) or [None])[-1]  # noqa: E731
        each = [c[0]] + [c[i] * (i + 1) - c[i - 1] * i for i in range(1, len(c))] if c else []; out[name] = dict(rc=r.returncode, s=round(time.time() - t0), mean=g(r"Mean\s+KLD:\s*([-\d.]+)"), err=g(r"Mean\s+KLD:\s*[-\d.]+ ±\s*([\d.]+)"), same=g(r"Same top(?: p)?:\s*([\d.]+)"), ppl=g(r"Final estimate: PPL = ([\d.]+)"), chunks=[round(v, 5) for v in each]); log(name, out[name]); json.dump(out, open(os.path.join(O, "kld.json"), "w"), indent=1); return r.returncode == 0
    GPU = ["-ngl", "-1", "--flash-attn", "on", "--ubatch-size", "2048"]; Q = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    for rn, rb, rx in (("vk", "mv", GPU + ["--device", "Vulkan0"]), ("cpu", "mv", ["--device", "none", "-ngl", "0", "--ubatch-size", "2048", "--cache-type-k", "f32", "--cache-type-v", "f32", "--flash-attn", "off"])):
        if not go(rn + "_save", rb, {}, rx + ["--save-all-logits", ref]): log("REFERENCE", rn, "FAILED"); continue
        A = [("f16_off", "u", BASE, GPU), ("f16_on", "u", ON, GPU), ("q8_off", "u", BASE, GPU + Q), ("q8_on", "u", ON, GPU + Q), ("f16_on_ub1024", "u", ON, GPU[:-1] + ["1024"])] + ([("mv_vulkan", "mv", {}, GPU + ["--device", "Vulkan0"])] if rn == "cpu" else [])
        for n, b, env, x in A: go(rn + "_" + n, b, env, x + ["--kl-divergence", "--kl-divergence-base", ref])
        for a, b in (("q8_on", "q8_off"), ("f16_on", "f16_off"), ("q8_on", "f16_on"), ("q8_off", "f16_off")):
            x, y = (out.get(rn + "_" + k, {}).get("chunks") or [] for k in (a, b))
            if x and len(x) == len(y): d = [i - j for i, j in zip(x, y)]; log("PAIR", rn, a, "minus", b, "%+.5f" % st.mean(d), "+- %.5f" % (st.stdev(d) / len(d) ** .5 if len(d) > 1 else 0), "by chunk", [round(v, 4) for v in d])
        os.remove(ref)
    log("=== K1290 DONE")
main()
