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


# ---------------- Windows HIP graphs crash (hipGraphLaunch, MTP depth 2) ----------------
TURNS = [
    "Write a complete, well commented Python module implementing a thread-safe LRU cache with TTL expiry, plus pytest tests.",
    "Now explain, step by step, the time and space complexity of every method, and propose two optimisations.",
    "Rewrite the module in Rust with the same behaviour, including the tests.",
    "Write a 900 word essay on the history of public-key cryptography, from Diffie-Hellman to post-quantum schemes.",
    "Summarise our whole conversation so far as a numbered list, then list five follow-up questions with answers.",
    "Write a long story (about 1000 words) about a lighthouse keeper who discovers a message in a bottle.",
]
MT = {"turns": TURNS, "params": dict(max_tokens=1500, **SAMPLED)}


def hg(model, c, spec_n=2, extra=()):
    spec = ["--spec-type", "none"] if spec_n == 0 else ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(spec_n)]
    return ["-m", model, "-ngl", "999", "-fa", "on", "-c", str(c), "--parallel", "4", "--kv-unified", "-ctk", "q8_0", "-ctv", "q8_0",
            "--jinja", "--no-context-shift", "-b", "2048", "-ub", "512"] + spec + list(extra)


def hg_arm(name, binname, args, env=None):
    return {"kind": "server", "name": name, "bin": binname, "args": args, "env": env or {}, "multiturn": MT,
            "health_timeout": 1500, "request_timeout": 1800, "group": "hg"}


OFF = {"GGML_CUDA_DISABLE_GRAPHS": "1"}
dump("w_hg_q4.json", [
    hg_arm("hg_q4_graphs_on_mtp2", "orocm", hg("{Q4}", 131072)),
    hg_arm("hg_q4_graphs_off_mtp2", "orocm", hg("{Q4}", 131072), OFF),
    hg_arm("hg_q4_graphs_on_nomtp", "orocm", hg("{Q4}", 131072, 0)),
    hg_arm("hg_q4_graphs_on_mtp2_chunk0", "orocm", hg("{Q4}", 131072), {"GGML_CUDA_GRAPH_CHUNK_SIZE": "0"}),
    hg_arm("hg_q4_graphs_on_mtp2_sysdll", "orocm_sys", hg("{Q4}", 131072)),
    hg_arm("hg_q4_graphs_on_mtp2_np1", "orocm", hg("{Q4}", 131072) + ["--parallel", "1", "--no-kv-unified"]),
])
dump("w_hg_q38.json", [
    hg_arm("hg_q38_b12966_graphs_on_mtp2", "orocm", hg("{Q38}", 144512)),
    hg_arm("hg_q38_b12827_graphs_on_mtp2", "orocm827", hg("{Q38}", 144512)),
    hg_arm("hg_q38_b12966_graphs_off_mtp2", "orocm", hg("{Q38}", 144512), OFF),
    hg_arm("hg_q38_b12966_graphs_on_nomtp", "orocm", hg("{Q38}", 144512, 0)),
])

# ---------------- round 2: HIP graphs crash under memory pressure, base (released source) vs fix, TheRock builds ----------------
CNT = [r"flushing", r"captured again", r"buffer pool full", r"retry succeeded", r"CUDA graph update failed", r"warmup reset"]


def hg2(name, binname, leave=None, env=None, verbose=True):
    args = hg("{Q4}", 131072) + (["--verbosity", "4"] if verbose else [])
    a = hg_arm(name, binname, args, env)
    a["count"] = CNT
    if leave is not None:
        a["ballast_leave_mib"] = leave
    return a


dump("w_hg2.json", [
    hg2("hg2_mbase_on_leave48", "mbase", 48),
    hg2("hg2_mfix_on_leave48", "mfix", 48),
    hg2("hg2_orocm_on_leave48", "orocm", 48, {"ROCBLAS_TENSILE_LIBPATH": None, "HIPBLASLT_TENSILE_LIBPATH": None}),
    hg2("hg2_mbase_off_leave48", "mbase", 48, OFF),
    hg2("hg2_mbase_on_leave512", "mbase", 512),
    hg2("hg2_mfix_on_leave512", "mfix", 512),
    hg2("hg2_mfix_on_speed", "mfix", None, None, False),
    hg2("hg2_mbase_on_speed", "mbase", None, None, False),
])


# ---------------- round 3: prebuilt under VRAM pressure, graphs on vs off; Vulkan 496K at the reporter's free memory ----------------
def p3(name, binname, leave, env=None, spec_n=2):
    a = hg_arm(name, binname, hg("{Q4}", 131072, spec_n) + ["-v"], env)
    a["count"] = CNT + [r"unspecified launch failure", r"out of memory"]
    a["ballast_leave_mib"] = leave
    return a


r3 = []
for leave in (48, 256, 1024):
    r3.append(p3("p3_on_leave%d" % leave, "orocm", leave))
    r3.append(p3("p3_off_leave%d" % leave, "orocm", leave, OFF))
r3.append(p3("p3_nomtp_leave48", "orocm", 48, None, 0))
w1 = {"kind": "server", "name": "p3_vk_studio_c496384_free77408", "bin": "ovk", "args": studio("{Q4}", 496384), "requests": LONG_REQ,
      "health_timeout": 1500, "group": "ws1", "ballast_pre_leave_mib": 77408}
r3.append(w1)
dump("w_p3.json", r3)


# ---------------- gemma-4-26B-A4B flash attention on ROCm vs off vs Vulkan (greedy) ----------------
GP = ["Explain in three sentences why the sky is blue.",
      "Write a Python function that returns the n-th Fibonacci number iteratively.",
      "List the first ten prime numbers, separated by commas."]
GREQ = [{"messages": [{"role": "user", "content": p}], "max_tokens": 64, "temperature": 0.0, "top_k": 1, "seed": 42} for p in GP]


def gem(name, binname, fa, extra=()):
    return {"kind": "server", "name": name, "bin": binname, "group": "gemfa", "requests": GREQ, "health_timeout": 900,
            "args": ["-m", "{GEM}", "-ngl", "999", "-fa", fa, "-c", "8192", "-np", "1", "--jinja"] + list(extra)}


gl = [gem("gem_orocm_fa1", "orocm", "on"), gem("gem_orocm_fa0", "orocm", "off"), gem("gem_ovk_fa1", "ovk", "on"), gem("gem_ovk_fa0", "ovk", "off"),
      gem("gem_orocm_fa1_ctx32k", "orocm", "on") | {"args": ["-m", "{GEM}", "-ngl", "999", "-fa", "on", "-c", "32768", "-np", "1", "--jinja"]}]
dump("w_gem.json", gl)
dump("l_gem.json", gl + [gem("gem_urocm_fa1", "urocm", "on"), gem("gem_urocm_fa0", "urocm", "off")])


# ---------------- gemma-4 FA, -ub 1 and a ~2k-token chat prompt, ROCm vs Vulkan ----------------
LONG2K = "Read the following text and then answer: what is the main subject, in two sentences?\n\n" + wiki[:8000]
G2REQ = [{"messages": [{"role": "user", "content": LONG2K}], "max_tokens": 64, "temperature": 0.0, "top_k": 1, "seed": 42}] + GREQ[:1]


def gem2(name, binname, fa, ub):
    return {"kind": "server", "name": name, "bin": binname, "group": "gemfa2", "requests": G2REQ, "health_timeout": 900, "request_timeout": 3600,
            "args": ["-m", "{GEM}", "-ngl", "999", "-fa", fa, "-c", "8192", "-np", "1", "--jinja", "-ub", str(ub), "-b", "2048"]}


g2 = [gem2("gem2_orocm_fa1_ub1", "orocm", "on", 1), gem2("gem2_orocm_fa1_ub512", "orocm", "on", 512), gem2("gem2_orocm_fa0_ub512", "orocm", "off", 512),
      gem2("gem2_ovk_fa1_ub1", "ovk", "on", 1), gem2("gem2_ovk_fa0_ub512", "ovk", "off", 512)]
dump("w_gem2.json", g2)
dump("l_gem2.json", g2)
