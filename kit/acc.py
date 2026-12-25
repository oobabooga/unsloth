"""acc.py WORK --models q4,g4,q35 [--pics] : accuracy of the Vulkan backend of two public llama.cpp releases, against the CPU with the same model file.
Text: 20 pieces of 2,048 tokens of wikitext-2 (test part), the second half of each piece is scored, 20,460 tokens per model. Tool: llama-perplexity of the package itself (--kl-divergence).
A = b13656-mix-4a00bd3, B = b13683-mix-ca6b126. The CPU run of A is the reference; the CPU run of B must agree with it (mean KL at most 5% of what Vulkan A has), else the table is printed against both.
Vulkan: A and B twice each with a micro-batch of 512, then once with 256 and once with 1024 (control = plain rounding), for Qwen4 also once with the experts on the CPU.
LIMITS, fixed 12-25 before the run: median and mean KL of B at most 1.10 times those of A, or not above the largest value of A over the three micro-batches; top-1 agreement at most 0.2 points lower. Else: REGRESSION.
--single: instead of the runs above, one token after the other (micro-batch 1, as when writing) and two at a time as the control. The only change of the Vulkan code between the releases is the work group size of matrix times vector on RDNA 3, which long micro-batches hardly use. Same limits; the largest value of A is taken over micro-batches 1, 2 and 512.
--pics: the four single pictures and the row of pictures of pics.py on the CPU and on Vulkan with both releases."""
import argparse, glob, json, os, re, subprocess, sys, tarfile, time, urllib.request, zipfile
from huggingface_hub import hf_hub_download as dl
a = argparse.ArgumentParser(); a.add_argument("work"); a.add_argument("--models", default="q4"); a.add_argument("--pics", action="store_true"); a.add_argument("--single", action="store_true"); a = a.parse_args(); W = os.path.abspath(a.work); H = os.path.dirname(os.path.abspath(__file__)); O = W + "/acc"; os.makedirs(O, exist_ok=True); T0 = time.time(); N = int(os.environ.get("CHUNKS", "20"))
TAG = {"A": "b13656-mix-4a00bd3", "B": "b13683-mix-ca6b126"}; D = {}
SHA = {"A": "eaead673c8baa8876f66beb2abb4e85aecdc9075b243c984f274914e104ec29d", "B": "a6a4a9c41b97e326defdb0fef4356e54dc13294553537a2586470d61d6400861"}
M = {"q4": ("unsloth/Qwen4-35B-A3B-GGUF", ["UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf" % i for i in (1, 2)]), "g4": ("unsloth/gemma-4-26B-A4B-it-GGUF", ["gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"]), "q35": ("unsloth/Qwen3.5-4B-GGUF", ["Qwen3.5-4B-UD-Q4_K_XL.gguf"])}
say = lambda *x: print("%5.0f" % (time.time() - T0), *x, flush=True)
import hashlib
for k, t in TAG.items():
    f = "%s/%s.tgz" % (W, t); urllib.request.urlretrieve("https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-linux-x64-vulkan.tar.gz" % (t, t), f); assert hashlib.sha256(open(f, "rb").read()).hexdigest() == SHA[k]
    os.makedirs("%s/%s" % (W, t), exist_ok=True); tarfile.open(f).extractall("%s/%s" % (W, t)); D[k] = os.path.dirname(glob.glob("%s/%s/**/llama-perplexity" % (W, t), recursive=True)[0])
z = W + "/wt.zip"; urllib.request.urlretrieve("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", z); zipfile.ZipFile(z).extractall(W); TXT = glob.glob(W + "/**/wiki.test.raw", recursive=True)[0]; R = {}


def run(m, name, rel, f, base, make=False, cpu=False, ub=512, more=()):
    L = "%s/%s_%s.log" % (O, m, name); c = [D[rel] + "/llama-perplexity", "-m", f, "-c", "2048", "-b", "2048", "-ub", str(ub), "--chunks", str(N), "--fit", "off", "--kl-divergence-base", base, *(["-f", TXT] if make else ["--kl-divergence"]), *(["--device", "none", "-ngl", "0"] if cpu else ["-ngl", "99"]), *more]; t = time.time()
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}; e["LD_LIBRARY_PATH"] = D[rel]
    with open(L, "w") as g: rc = subprocess.run(c, stdout=g, stderr=subprocess.STDOUT, env=e, timeout=3600).returncode
    s = open(L, errors="replace").read(); card = sum(float(x) for x in re.findall(r"Vulkan0 model buffer size\s*=\s*([\d.]+)", s)); r = {"rc": rc, "sec": round(time.time() - t), "card_mib": card}
    for k, p in (("mean", r"Mean\s+KLD:\s*([-\d.]+)"), ("err", r"Mean\s+KLD:\s*[-\d.]+ ±\s*([\d.]+)"), ("median", r"Median\s+KLD:\s*([-\d.]+)"), ("p99", r"99\.0%\s+KLD:\s*([-\d.]+)"), ("max", r"Maximum KLD:\s*([-\d.]+)"), ("top1", r"Same top p:\s*([\d.]+)"), ("ppl", r"Mean PPL\(Q\)\s*:\s*([\d.]+)")):
        q = re.findall(p, s); r[k] = float(q[-1]) if q else None
    c = [float(x) for x in re.findall(r"^\s*\d+\s+[\d.]+ ±\s+[\d.]+\s+[-\d.]+ ±\s+[\d.]+\s+([-\d.]+) ±", s, re.M)]; r["pieces"] = [round((i + 1) * x - i * (c[i - 1] if i else 0), 5) for i, x in enumerate(c)]
    if rc or (not cpu and card < 100) or (cpu and card): say("BAD RUN", m, name, r, s[-900:]); r["bad"] = True
    R.setdefault(m, {})[name] = r; json.dump(R, open(O + "/acc.json", "w"), indent=0); say(m, name, {k: v for k, v in r.items() if k != "pieces"}); return r


for m in filter(None, a.models.split(",")):
    f = [dl(M[m][0], x, local_dir=W + "/m/" + m) for x in M[m][1]][0]; base = W + "/base_" + m; say(m, "files ready")
    run(m, "cpu_A_base", "A", f, base, make=True, cpu=True)
    if a.single:
        run(m, "vk_A_512", "A", f, base); [run(m, "vk_%s_%d" % (r, u), r, f, base, ub=u) for u, r in ((1, "A"), (1, "B"), (2, "B"), (2, "A"))]; os.remove(base); q = R[m]; ok = {}
        try:
            for u in (1, 2):
                A, B = q["vk_A_%d" % u], q["vk_B_%d" % u]
                for k in ("mean", "median"): top = max(q[x][k] for x in ("vk_A_512", "vk_A_1", "vk_A_2")); ok["%s_%d" % (k, u)] = B[k] <= 1.10 * A[k] or B[k] <= top; say("LIMIT", m, "micro-batch", u, k, "A %.6f, B %.6f, ratio %.3f, largest of A %.6f:" % (A[k], B[k], B[k] / max(A[k], 1e-9), top), "ok" if ok["%s_%d" % (k, u)] else "WORSE")
                ok["top1_%d" % u] = B["top1"] >= A["top1"] - .2; say("LIMIT", m, "micro-batch", u, "top-1 A %.3f B %.3f, same numbers in every piece: %s" % (A["top1"], B["top1"], A["pieces"] == B["pieces"]))
            say("VERDICT ACC", m, "one token at a time", "PASS" if all(ok.values()) and not any(x.get("bad") for x in q.values()) else "NOT PASSED", ok)
        except Exception as x: say("VERDICT ACC", m, "NOT DECIDED", repr(x)[:200])  # noqa: BLE001
        continue
    for n in ("1", "2"): [run(m, "vk_%s_512_%s" % (r, n), r, f, base) for r in ("AB", "BA")[n == "2"]]
    run(m, "cpu_B", "B", f, base, cpu=True)
    for u in (256, 1024): [run(m, "vk_%s_%d" % (r, u), r, f, base, ub=u) for r in "AB"]
    if m == "q4": [run(m, "vk_%s_cpumoe" % r, r, f, base, more=["--cpu-moe"]) for r in "AB"]
    os.remove(base); q = R[m]
    try:
        A, B = q["vk_A_512_1"], q["vk_B_512_1"]; ctl = [A, q["vk_A_512_2"], q["vk_A_256"], q["vk_A_1024"]]; cb = q["cpu_B"]["mean"]; ok = {}
        say("CPU", m, "B against A: mean KL %s, top-1 %s -> %s" % (cb, q["cpu_B"]["top1"], "AGREE" if cb <= .05 * A["mean"] else "DO NOT AGREE, reference is the CPU run of A"))
        for k in ("mean", "median"): top = max(x[k] for x in ctl); ok[k] = B[k] <= 1.10 * A[k] or B[k] <= top; say("LIMIT", m, k, "A %.6f, B %.6f, ratio %.3f, control of A %.6f to %.6f, control of B %.6f to %.6f:" % (A[k], B[k], B[k] / max(A[k], 1e-9), min(x[k] for x in ctl), top, min(q["vk_B_%s" % x][k] for x in ("512_1", "256", "1024")), max(q["vk_B_%s" % x][k] for x in ("512_1", "256", "1024"))), "ok" if ok[k] else "WORSE")
        ok["top1"] = B["top1"] >= A["top1"] - .2; say("LIMIT", m, "top-1 A %.3f B %.3f:" % (A["top1"], B["top1"]), "ok" if ok["top1"] else "WORSE"); say("VERDICT ACC", m, "PASS" if all(ok.values()) and not any(x.get("bad") for x in q.values()) else "NOT PASSED", ok)
    except Exception as x: say("VERDICT ACC", m, "NOT DECIDED", repr(x)[:200])  # noqa: BLE001
if a.pics:
    P = [dl("unsloth/Qwen4-35B-A3B-GGUF", x, local_dir=W + "/m/q4s") for x in ("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", "mmproj-F16.gguf")]
    for w, more in (("cpu", ["--device", "none", "--no-mmproj-offload"]), ("Vulkan", ["--cpu-moe"]), ("Vulkan", [])):
        for r in "AB":
            n = "%s_%s%s" % (w, r, "" if more else "_all"); t = time.time(); p = subprocess.run([sys.executable, "-u", H + "/pics.py", n, D[r], P[0], P[-1], O, *more], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=dict(os.environ, WANT=w, PARTS="seq")); open(O + "/pics_%s.txt" % n, "w").write(p.stdout); say("PICTURES", n, "%.0f s" % (time.time() - t), [l for l in p.stdout.splitlines() if l.startswith("VERDICT")][-1:])
say("==== ACC OVER")
