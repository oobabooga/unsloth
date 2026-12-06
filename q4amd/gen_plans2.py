#!/usr/bin/env python3
"""Plans for amd-ci-q4rdna: session decay (q4dev), MTP 0/1/2 sweep (q4run), Vulkan 496K warmup crash (q4run)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "plans")
os.makedirs(P, exist_ok=True)
wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()


def dump(name, plan):
    with open(os.path.join(P, name), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=1)
    print(name, len(plan), "arms")


def mtp(n):
    return ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)] if n else ["--spec-type", "none"]


# ---- item 1: 15-turn growing chat, reporter-shaped (64K, q4_0 KV, vision, MTP 2), Studio's server shape and log level
Q4M = "{M}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
desk = ["-m", Q4M, "--mmproj", "{M}/mmproj-F16.gguf", "-ngl", "999", "-c", "65536", "-fa", "on", "--jinja", "-ctk", "q4_0", "-ctv", "q4_0",
        "--parallel", "4", "--kv-unified", "--no-context-shift", "--verbosity", "4"]
O = {"sessions": 2, "turns": 15, "max_tokens": 1200, "probe_at": [5, 10]}
NOG = {"GGML_CUDA_DISABLE_GRAPHS": "1"}
sess = []
for name, b, extra, env in [("S_rocm_mtp2_graphs", "orocm", mtp(2), None), ("S_rocm_mtp2_nographs", "orocm", mtp(2), NOG),
                            ("S_rocm_nomtp_graphs", "orocm", mtp(0), None), ("S_rocm_nomtp_nographs", "orocm", mtp(0), NOG)]:
    e = {"name": name, "bin": b, "test": "session", "args": desk + extra, "opts": dict(O)}
    if env:
        e["env"] = env
    sess.append(e)
dump("w_sess.json", sess)

# ---- item 3: MTP 0 / 1 / 2 decode, short chat + 8k prompt, Studio's server shape (q8_0 KV, -np 4 -kvu)
SAMPLED = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 42}
PROMPTS = [
    "Write a Python function that parses an ISO 8601 date string without using datetime, with tests.",
    "Explain how a refrigerator works to a curious 12 year old, in about 300 words.",
    "Solve step by step: a train leaves at 9:40 at 72 km/h, a second at 10:05 at 90 km/h on the same track. When does the second catch up?",
]
REQS = [dict(messages=[{"role": "user", "content": p}], max_tokens=512, **SAMPLED) for p in PROMPTS] + [
    {"messages": [{"role": "user", "content": PROMPTS[0]}], "max_tokens": 512, "temperature": 0.0, "seed": 42},
    {"messages": [{"role": "user", "content": "Summarize this text in a detailed paragraph:\n\n" + wiki[:32000]}], "max_tokens": 384,
     "temperature": 0.0, "seed": 42}]


def mtp_plan(prefix, bins):
    arms = []
    for b in bins:
        for n in (0, 1, 2):
            arms.append({"kind": "server", "name": "%s_%s_mtp%d" % (prefix, b, n), "bin": b, "group": "mtp", "health_timeout": 1500,
                         "args": ["-m", "{Q4}", "-ngl", "999", "-c", "65536", "-fa", "on", "--parallel", "4", "--kv-unified",
                                  "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--no-context-shift"] + mtp(n),
                         "requests": REQS, "env": {}})
    return arms


dump("w_mtp.json", mtp_plan("w", ["orocm", "ovk"]))
dump("l_mtp.json", mtp_plan("l", ["orocm", "ovk"]))

# ---- item 2: Vulkan 496K warmup crash, reporter config (UD-Q2_K_XL, mmproj on GPU, Studio args, 77408 MiB free)
def studio(c, extra=()):
    return (["-m", "{Q2}", "--mmproj", "{MMP}", "-ngl", "999", "-fa", "on", "-c", str(c), "--parallel", "4", "--kv-unified",
             "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--load-mode", "none",
             "--lazy-mode", "off", "--ctx-checkpoints", "25", "--fit", "on", "--fit-target", "1504", "--jinja", "--no-context-shift",
             "--verbosity", "4"] + list(extra))


LONG_REQ = [{"messages": [{"role": "user", "content": "Summarize this text in two sentences:\n\n" + wiki[:24000]}], "max_tokens": 64,
             "temperature": 0.0},
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello in five languages."}]}], "max_tokens": 64,
             "temperature": 0.0}]
CNT = ["compute buffer size", "kv_cache: size", "warming up", "graph splits"]
crash = []
for rep in range(2):
    for name, args, pre in [("c496_free77408", studio(496384), 77408), ("c496_nopress", studio(496384), None),
                            ("c496_free77408_fa_off", studio(496384, ["-fa", "off"]), 77408),
                            ("c496_free77408_mmproj_cpu", studio(496384, ["--no-mmproj-offload"]), 77408),
                            ("c496_free77408_nomtp", studio(496384, ["--spec-type", "none"]), 77408)]:
        a = {"kind": "server", "name": "w_vk_%s_r%d" % (name, rep), "bin": "ovk", "args": args, "requests": LONG_REQ, "health_timeout": 1500,
             "group": "crash", "env": {}, "count": CNT}
        if pre is not None:
            a["ballast_pre_leave_mib"] = pre
        crash.append(a)
dump("w_crash2.json", crash)

# ---- item 2, round 2: Vulkan-visible pressure (a second llama-server holding device memory), since the HIP ballast held only ~1 GB
BAL = {"bal131k": ["-m", "{Q2}", "-ngl", "999", "-fa", "on", "-c", "131072", "-np", "1", "-ctk", "f16", "-ctv", "f16", "--spec-type", "none",
                   "--load-mode", "none", "--no-warmup"],
       "bal262k": ["-m", "{Q2}", "-ngl", "999", "-fa", "on", "-c", "262144", "-np", "1", "-ctk", "f16", "-ctv", "f16", "--spec-type", "none",
                   "--load-mode", "none", "--no-warmup"]}
crash3 = []
for rep in range(3):
    for bn in ("bal262k", "bal131k"):
        crash3.append({"kind": "server", "name": "w_vk_c496_%s_r%d" % (bn, rep), "bin": "ovk", "args": studio(496384), "requests": LONG_REQ,
                       "health_timeout": 1500, "group": "crash", "env": {}, "count": CNT, "ballast_server": BAL[bn]})
dump("w_crash3.json", crash3)

# ---- extra: Vulkan SET_ROWS abort ("pre-allocated tensor cache_k_l3 ... cannot run SET_ROWS"): fit-params vs llama-server load, ours vs upstream
SHORT = [{"messages": [{"role": "user", "content": "Say hello in five languages."}], "max_tokens": 32, "temperature": 0.0}]
fv = []
B0 = ["-m", "{Q2}", "-ngl", "999", "-fa", "on"]
for b in ("ovk", "uvk"):
    fv.append({"kind": "cmd", "name": "fv_%s_fitparams_np4" % b, "bin": b, "exe": "llama-fit-params", "args": B0 + ["--parallel", "4"],
               "timeout": 900, "grep": [r"SET_ROWS", r"pre-allocated", r"n_ctx", r"KV buffer", r"kv_cache: size", r"error", r"-c "], "tail": 20})
    for name, extra in [("srv_np4", ["--parallel", "4"]), ("srv_np4_kvu", ["--parallel", "4", "--kv-unified"]),
                        ("srv_np4_q8kv", ["--parallel", "4", "-ctk", "q8_0", "-ctv", "q8_0"]), ("srv_np4_fitoff", ["--parallel", "4", "--fit", "off"]),
                        ("srv_default", []), ("srv_np4_faoff", ["--parallel", "4", "-fa", "off"]),
                        ("srv_c4m_np1_fitoff", ["--parallel", "1", "-c", "4194304", "--fit", "off", "-ctv", "q4_0"])]:
        fv.append({"kind": "server", "name": "fv_%s_%s" % (b, name), "bin": b, "args": B0 + extra, "requests": SHORT, "health_timeout": 900,
                   "group": "fitvk", "env": {}, "count": ["SET_ROWS", "pre-allocated"]})
fv.append({"kind": "cmd", "name": "fv_vulkaninfo", "bin": "ovk", "exe": "llama-server", "args": ["--list-devices"], "timeout": 60, "tail": 10})
dump("l_fitvk.json", fv)

# ---- extra fix check: per-stream KV writes (pin-vksetrows) on upstream b12966 (9a811bab3c4) base U0 vs U1, Vulkan, gfx1151
NOTHINK = {"enable_thinking": False}
PAR = [{"messages": [{"role": "user", "content": q}], "max_tokens": 64, "temperature": 0.0, "chat_template_kwargs": NOTHINK}
       for q in ["Write a short poem about the sea.", "List five prime numbers and explain why they are prime.",
                 "What is the capital of France? Answer in one sentence.", "Describe a cat in three sentences."]]
vs = []
for b in ("U0", "U1"):
    vs.append({"kind": "cmd", "name": "vs_%s_fitparams_np4" % b, "bin": b, "exe": "llama-fit-params", "args": B0 + ["--parallel", "4", "-lv", "4"],
               "timeout": 900, "grep": [r"SET_ROWS", r"pre-allocated", r"per stream", r"n_ctx", r"-c ", r"error"], "tail": 15})
    for name, extra, env in [("srv_np4_fa_on", ["--parallel", "4"], {}), ("srv_np4_fa_off", ["--parallel", "4", "-fa", "off"], {}),
                             ("md5_np4_c32k_fa_on", ["--parallel", "4", "-c", "32768", "--fit", "off"], {}),
                             ("md5_np4_c32k_fa_off", ["--parallel", "4", "-c", "32768", "--fit", "off", "-fa", "off"], {})]:
        vs.append({"kind": "server", "name": "vs_%s_%s" % (b, name), "bin": b, "args": B0 + extra + ["-lv", "4"], "requests": PAR, "concurrent": True,
                   "health_timeout": 900, "group": "vksr", "env": env, "count": ["SET_ROWS", "pre-allocated", "writing the cache per stream"]})
for name, extra, env in [("md5_np4_c32k_fa_on_forced", ["--parallel", "4", "-c", "32768", "--fit", "off"], {"LLAMA_KV_SET_ROWS_PER_STREAM": "1"}),
                         ("md5_np4_c32k_fa_off_forced", ["--parallel", "4", "-c", "32768", "--fit", "off", "-fa", "off"], {"LLAMA_KV_SET_ROWS_PER_STREAM": "1"}),
                         ("srv_np4_fa_on_killswitch", ["--parallel", "4"], {"LLAMA_KV_SET_ROWS_PER_STREAM": "0"})]:
    vs.append({"kind": "server", "name": "vs_U1_%s" % name, "bin": "U1", "args": B0 + extra + ["-lv", "4"], "requests": PAR, "concurrent": True,
               "health_timeout": 900, "group": "vksr", "env": env, "count": ["SET_ROWS", "pre-allocated", "writing the cache per stream"]})
dump("l_vksr.json", vs)
