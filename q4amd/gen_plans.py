#!/usr/bin/env python3
"""Writes the q4run plans for round 1 (run locally; the JSON files ride in the branch)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "plans")
os.makedirs(P, exist_ok=True)
wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()
LONG = wiki[:24000]  # ~6k tokens


def dump(name, plan):
    with open(os.path.join(P, name), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=1)
    print(name, len(plan), "arms")


SAMPLED = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 42}
PROMPTS = [
    "Write a Python function that parses an ISO 8601 date string without using datetime, with tests.",
    "Explain how a refrigerator works to a curious 12 year old, in about 300 words.",
    "Solve step by step: a train leaves at 9:40 at 72 km/h, a second at 10:05 at 90 km/h on the same track. When does the second catch up?",
]
MTP_REQS = [dict(messages=[{"role": "user", "content": p}], max_tokens=512, **SAMPLED) for p in PROMPTS] + [
    {"messages": [{"role": "user", "content": PROMPTS[0]}], "max_tokens": 512, "temperature": 0.0, "seed": 42}]
LONG_REQ = [{"messages": [{"role": "user", "content": "Summarize this text in two sentences:\n\n" + LONG}], "max_tokens": 64, "temperature": 0.0}]

BENCH_A = ["-ngl", "99", "-fa", "1", "-p", "512", "-n", "128", "-d", "0,8192,32768", "-r", "2"]
BENCH_PP32K = ["-ngl", "99", "-fa", "1", "-p", "32768", "-n", "0", "-ub", "2048", "-b", "2048", "-r", "1"]
BENCH_PPLONG = ["-ngl", "99", "-fa", "1", "-p", "2048", "-ub", "1024", "-b", "2048", "-n", "0", "-d", "0,16384,32768,65536", "-r", "2"]
TG_FUSE = ["-ngl", "99", "-fa", "1", "-p", "0", "-n", "128", "-d", "0,8192", "-r", "5"]


def studio(model, c, extra=()):
    a = ["-m", model, "-ngl", "999", "-fa", "on", "-c", str(c), "--parallel", "4", "--kv-unified", "-ctk", "q8_0", "-ctv", "q8_0",
         "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--load-mode", "none", "--lazy-mode", "off", "--ctx-checkpoints", "25",
         "--fit", "on", "--fit-target", "1504", "--jinja"]
    return a + list(extra)


def plain(model, c, extra=()):
    return ["-m", model, "-ngl", "999", "-fa", "on", "-c", str(c), "-np", "4", "-kvu", "-ctk", "q8_0", "-ctv", "q8_0"] + list(extra)


def crash_arms(prefix, vk="ovk", rocm="orocm", up="uvk", model="{Q2}"):
    arms = []

    def s(name, binname, args, env=None, req=LONG_REQ):
        arms.append({"kind": "server", "name": prefix + name, "bin": binname, "args": args, "env": env or {}, "requests": req,
                     "health_timeout": 1500, "group": "ws1"})
    s("vk_studio_c32768", vk, studio(model, 32768))
    s("vk_studio_c496384", vk, studio(model, 496384))
    s("vk_studio_c262144", vk, studio(model, 262144))
    s("vk_studio_c131072", vk, studio(model, 131072))
    s("vk_studio_c496384_nowarmup", vk, studio(model, 496384, ["--no-warmup"]))
    s("vk_studio_c496384_nomtp", vk, [x for x in studio(model, 496384)] + ["--spec-type", "none"])
    s("vk_studio_c496384_np1", vk, studio(model, 496384) + ["--parallel", "1", "--no-kv-unified"])
    s("vk_studio_c496384_nohost", vk, studio(model, 496384, ["--no-host"]))
    s("vk_studio_c496384_f16kv", vk, studio(model, 496384) + ["-ctk", "f16", "-ctv", "f16"])
    s("vk_studio_c496384_lazyon", vk, studio(model, 496384) + ["--lazy-mode", "on"])
    s("vk_studio_c496384_maxbuf4g", vk, studio(model, 496384), env={"GGML_VK_FORCE_MAX_BUFFER_SIZE": "4294967296"})
    s("vk_plain_c496384", vk, plain(model, 496384))
    if up:
        s("upvk_plain_c32768", up, plain(model, 32768))
        s("upvk_plain_c496384", up, plain(model, 496384))
    if rocm:
        s("rocm_studio_c496384", rocm, studio(model, 496384))
    return arms


# ---------------- Windows crash repro (WS1) ----------------
dump("w_crash.json", crash_arms("w_"))

# ---------------- Windows timing (WS4 / WS5) ----------------
wb = []
for b in ("ovk", "orocm", "uvk", "urocm"):
    wb.append({"kind": "bench", "name": "w_ws5_%s_A" % b, "bin": b, "args": ["-m", "{Q4}"] + BENCH_A, "group": "ws5", "timeout": 5400})
    wb.append({"kind": "bench", "name": "w_ws5_%s_pp32k" % b, "bin": b, "args": ["-m", "{Q4}"] + BENCH_PP32K, "group": "ws5", "timeout": 3600})
for b in ("ovk", "orocm"):
    for n in (0, 1, 2, 3):
        spec = ["--spec-type", "none"] if n == 0 else ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)]
        wb.append({"kind": "server", "name": "w_ws4_%s_mtp%d" % (b, n), "bin": b, "group": "ws4",
                   "args": ["-m", "{Q4}", "-ngl", "999", "-fa", "on", "-c", "32768", "-np", "1", "--jinja"] + spec,
                   "requests": MTP_REQS, "health_timeout": 1200})
dump("w_bench.json", wb)

# ---------------- Linux exclusive timing ----------------
lb = []
# WS2: the upstream pair that differs only by the sync-warp refactor (same toolchain), then the shipped line with and without the fix
for b in ("P0hip", "P1hip"):
    lb.append({"kind": "bench", "name": "l_ws2_%s_q36" % b, "bin": b, "args": ["-m", "{Q36}"] + BENCH_PPLONG, "group": "ws2", "timeout": 5400})
for b in ("M0hip", "M1hip", "orocm"):
    lb.append({"kind": "bench", "name": "l_ws2_%s_q4" % b, "bin": b, "args": ["-m", "{Q4}"] + BENCH_PPLONG, "group": "ws2", "timeout": 5400})
dump("l_ws2.json", lb)

l5 = []
for b in ("orocm", "ovk", "urocm", "uvk", "int3hip", "int3vk", "q4vk", "M1hip", "M1vk"):
    l5.append({"kind": "bench", "name": "l_ws5_%s_A" % b, "bin": b, "args": ["-m", "{Q4}"] + BENCH_A, "group": "ws5", "timeout": 5400})
    l5.append({"kind": "bench", "name": "l_ws5_%s_pp32k" % b, "bin": b, "args": ["-m", "{Q4}"] + BENCH_PP32K, "group": "ws5", "timeout": 3600})
l5.append({"kind": "bench", "name": "l_ws5_int3hip_split1_A", "bin": "int3hip", "args": ["-m", "{Q4}"] + BENCH_A, "group": "ws5",
           "env": {"LLAMA_QWEN4EXP_MERGED_SPLIT": "1"}, "timeout": 5400})
dump("l_ws5.json", l5)

l3 = []
for b in ("M0vk", "M1vk", "int3vk", "q4vk"):
    l3.append({"kind": "bench", "name": "l_ws3_%s_tg" % b, "bin": b, "args": ["-m", "{Q4}"] + TG_FUSE, "group": "ws3", "timeout": 2400})
dump("l_ws3.json", l3)

l3c = []
for b in ("M0vk", "M1vk", "int3vk", "q4vk"):
    l3c.append({"kind": "cmd", "name": "l_ws3_%s_perflog" % b, "bin": b, "exe": "llama-bench", "group": "ws3",
                "args": ["-m", "{Q4}", "-ngl", "99", "-fa", "1", "-p", "0", "-n", "4", "-r", "1"],
                "env": {"GGML_VK_PERF_LOGGER": "1"}, "count": [r"HC_POST_GATE", r"DSV4_HC_POST", r"SIGMOID", r"\bSCALE\b"],
                "grep": [r"HC_POST", r"SIGMOID", r"SCALE"], "tail": 10, "timeout": 900})
for b in ("ovk", "q4vk"):
    for tag, ba in (("pp512", ["-p", "512", "-n", "0", "-r", "1"]), ("tg_d8192", ["-p", "0", "-n", "16", "-d", "8192", "-r", "1"])):
        l3c.append({"kind": "cmd", "name": "l_ws5_%s_perflog_%s" % (b, tag), "bin": b, "exe": "llama-bench", "group": "ws5",
                    "args": ["-m", "{Q4}", "-ngl", "99", "-fa", "1"] + ba, "env": {"GGML_VK_PERF_LOGGER": "1"},
                    "count": [r"HC_POST_GATE"], "grep": [r"Total"], "tail": 5, "timeout": 1200})
dump("l_ws3_perflog.json", l3c)

l4 = []
for b in ("orocm", "ovk", "int3hip", "int3vk"):
    for n in (0, 1, 2, 3):
        spec = ["--spec-type", "none"] if n == 0 else ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)]
        l4.append({"kind": "server", "name": "l_ws4_%s_mtp%d" % (b, n), "bin": b, "group": "ws4",
                   "args": ["-m", "{Q4}", "-ngl", "999", "-fa", "on", "-c", "32768", "-np", "1", "--jinja"] + spec,
                   "requests": MTP_REQS, "health_timeout": 1200})
dump("l_ws4.json", l4)

# ---------------- Linux correctness (shared GPU) ----------------
lc = []
for b in ("M0vk", "M1vk", "int3vk", "q4vk"):
    for op in ("DSV4_HC_POST", "HC_POST_NORM", "DSV4_HC_PRE"):
        lc.append({"kind": "cmd", "name": "l_tbo_%s_%s" % (b, op), "bin": b, "exe": "test-backend-ops", "group": "tbo",
                   "args": ["test", "-b", "Vulkan0", "-o", op], "count": [r"\bOK\b", r"\bFAIL\b", r"not supported"],
                   "grep": [r"FAIL", r"tests passed", r"Backend"], "timeout": 1800})
HIP_OPS = ["SOFT_MAX", "FLASH_ATTN_EXT", "ARGMAX", "TOP_K", "ARGSORT", "SUM_ROWS", "RMS_NORM", "NORM", "MUL_MAT_ID", "GATED_DELTA_NET",
           "CUMSUM", "GROUP_NORM", "L2_NORM", "MUL_MAT", "GET_ROWS", "SSM_SCAN", "SSM_CONV"]
for b in ("M0hip", "M1hip"):
    for op in HIP_OPS:
        lc.append({"kind": "cmd", "name": "l_tbo_%s_%s" % (b, op), "bin": b, "exe": "test-backend-ops", "group": "tbo",
                   "args": ["test", "-b", "ROCm0", "-o", op], "count": [r"\bOK\b", r"\bFAIL\b", r"not supported"],
                   "grep": [r"FAIL", r"tests passed", r"Backend"], "timeout": 3600})
KL = ["-m", "{Q4}", "-ngl", "999", "-fa", "on", "-f", "{WIKI}", "-c", "512", "--chunks", "12"]
for base, heads in (("M0vk", ("M0vk", "M1vk")), ("int3vk", ("q4vk",)), ("M0hip", ("M1hip",))):
    lc.append({"kind": "ppl", "name": "l_kld_base_%s" % base, "bin": base, "args": KL + ["--kl-divergence-base", "{W}/kld_%s.bin" % base],
               "group": "kld", "timeout": 3600})
    for h in heads:
        lc.append({"kind": "ppl", "name": "l_kld_%s_vs_%s" % (h, base), "bin": h, "group": "kld", "timeout": 3600,
                   "args": KL + ["--kl-divergence-base", "{W}/kld_%s.bin" % base, "--kl-divergence"]})
dump("l_correct.json", lc)
dump("l_crash.json", crash_arms("l_", up="uvk", rocm="orocm"))
