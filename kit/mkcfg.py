#!/usr/bin/env python3
"""mkcfg.py LEG SERVER MODEL_DIR OUT.json LIBDIR ROUNDS BACKEND(rocm|vulkan)
Argv = Studio's own launch plan (W/temp/amddraft/pl, 12-22), minus the video flags no cell uses. Legs:
 m24  Muse on 24 GB: N today (ngram-mod, 196096), C the PR plan (221440, Q4_K_M projector), D DFlash2 alone (227072)
 q24  Qwen4 UD-Q4_K_XL on 24 GB (mild spill): M2 today, M3 the same at depth 3, F3 Studio's plan with DFlash2, M2g = mtp:2 on F3's context and -ub
 q16  Qwen4 UD-IQ3_XXS on 16 GB: the same arms
 m32  Muse on 32 GB, N and C (Vulkan)"""
import json, os, sys
leg, server, md, out, lib, rounds, be = sys.argv[1:8]; rounds = int(rounds)
P = lambda f: md + "/" + f
MU = P("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"); NG = "--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64".split()
def muse(ctx, cram, kind, proj):
    a = ["-m", MU, "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", str(ctx)] + (["--cache-ram", str(cram)] if cram else [])
    a += "-ngl -1 --fit off --metrics --kv-unified --jinja --verbosity 4".split()
    d = ["--model-draft", P("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")]
    a += {"N": ["--spec-default"], "R": [], "D": d + "--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-n-ubatch 68".split(),
          "D3": d + "--spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-ubatch 68".split(),
          "C": d + "--spec-type ngram-mod,draft-dflash --spec-draft-n-max 7".split() + NG + ["--spec-draft-n-ubatch", "68"],
          "C3": d + "--spec-type ngram-mod,draft-dflash --spec-draft-n-max 3".split() + NG + ["--spec-draft-n-ubatch", "68"]}[kind]
    return a + ["--chat-template-kwargs", '{"reasoning_effort": "high"}', "--mmproj", P("mmproj-Muse-Glimmer-1.5-30B-%s.gguf" % proj), "--ctx-checkpoints", "10", "--load-mode", "none"]
def qwen(q, ctx, ub, cram, kv, ft, spec):
    a = ["-m", P("Qwen4-35B-A3B-UD-%s-00001-of-00002.gguf" % q), "--parallel", "2", "--flash-attn", "on", "--no-context-shift", "-c", str(ctx)]
    a += (["--ubatch-size", str(ub)] if ub else []) + (["--cache-ram", str(cram)] if cram else []) + "--fit on --metrics --kv-unified --jinja --verbosity 4".split()
    a += ["--fit-target", str(ft)] + (["--cache-type-k", kv, "--cache-type-v", kv] if kv else [])
    if spec.startswith("mtp"): a += ["--spec-type", "draft-mtp", "--spec-draft-n-max", spec[-1], "--spec-draft-sampling", "probabilistic"]
    elif spec.startswith("df"): a += ["--model-draft", P("dflash-Qwen4-35B-A3B-Q8_0.gguf"), "--spec-type", "draft-dflash", "--spec-draft-n-max", spec[-1], "--spec-draft-n-ubatch", "64"]
    return a + ["--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": true}', "--mmproj", P("mmproj-F16.gguf"), "--ctx-checkpoints", "26",
                "--load-mode", "none", "--lazy-mode", "off", "--no-mmproj-offload", "--moe-cache-mib", "auto"]
MAIN = ["warm", "d0", "chat", "d16k", "edit", "mix4"]
if leg == "m24":
    A = {"N": muse(196096, 0, "N", "BF16"), "C": muse(221440, 8756, "C", "Q4_K_M"), "D": muse(227072, 8828, "D", "Q4_K_M"), "R": muse(196096, 0, "R", "BF16"),
         "C3": muse(221440, 8756, "C3", "Q4_K_M")}
    order = [["N", "C", "C_aa", "N_aa", "D", "C3"], ["N_aa", "C3", "D", "C_aa", "C", "N"]]; lp = ["R", "N", "C", "D"]; bal = 24300
elif leg == "q24":
    A = {"M2": qwen("Q4_K_XL", 178432, 1024, 6008, None, 1213, "mtp2"), "M3": qwen("Q4_K_XL", 178432, 1024, 6008, None, 1213, "mtp3"),
         "F3": qwen("Q4_K_XL", 207872, 1536, 6008, None, 1740, "df3"), "M2g": qwen("Q4_K_XL", 207872, 1536, 6008, None, 1740, "mtp2"),
         "R": qwen("Q4_K_XL", 178432, 1024, 6008, None, 1213, "none")}
    order = [["M2", "F3", "F3_aa", "M2_aa", "M3", "M2g"], ["M2_aa", "M2g", "M3", "F3_aa", "F3", "M2"]]; lp = ["R", "M2", "F3"]; bal = 24300
elif leg == "q16":
    A = {"M2": qwen("IQ3_XXS", 166656, 1024, 0, "q8_0", 992, "mtp2"), "M3": qwen("IQ3_XXS", 166656, 1024, 0, "q8_0", 992, "mtp3"),
         "F3": qwen("IQ3_XXS", 131328, 0, 0, None, 1518, "df3"), "M2g": qwen("IQ3_XXS", 131328, 0, 0, None, 1518, "mtp2"),
         "R": qwen("IQ3_XXS", 166656, 1024, 0, "q8_0", 992, "none")}
    order = [["M2", "F3", "F3_aa", "M2_aa", "M3", "M2g"], ["M2_aa", "M2g", "M3", "F3_aa", "F3", "M2"]]; lp = ["R", "M2", "F3"]; bal = 16150
elif leg == "m32":
    A = {"N": muse(770560, 13234, "N", "BF16"), "C": muse(571904, 13205, "C", "BF16"), "R": muse(770560, 13234, "R", "BF16")}
    order = [["N", "C", "C_aa", "N_aa"], ["N_aa", "C_aa", "C", "N"]]; lp = ["R", "N", "C"]; bal = None
elif leg in ("qsh", "msh"):   # Strix Halo: Studio's own argv there (ROCm plans blind: 65536, --fit on; Vulkan: 1M, -ngl -1)
    vk = be == "vulkan"; NGM = ["ngram-mod,draft-mtp"]; bal = None
    if leg == "qsh":
        b = ["-m", P("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")] + ("--parallel 4 --flash-attn on --no-context-shift -c 1048576 --ubatch-size 1024 --cache-ram 27980 -ngl -1 --fit off" if vk else
             "--parallel 2 --flash-attn on --no-context-shift -c 65536 --fit on").split() + "--metrics --kv-unified --jinja --verbosity 4".split()
        t = ["--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": true}', "--mmproj", P("mmproj-F16.gguf")] + (["--ctx-checkpoints", "25"] if vk else ["--load-mode", "none"])
        mt = lambda n: ["--spec-type"] + (["draft-mtp"] if vk else NGM) + ["--spec-draft-n-max", str(n)] + ([] if vk else NG) + ["--spec-draft-sampling", "probabilistic"] + ([] if vk else ["--fit-target", "1504"])
        df = lambda n, c: ["--model-draft", P("dflash-Qwen4-35B-A3B-Q8_0.gguf"), "--spec-type", ("ngram-mod," if c else "") + "draft-dflash", "--spec-draft-n-max", str(n)] + (NG if c else []) + ["--spec-draft-n-ubatch", "64"] + ([] if vk else ["--fit-target", "2030"])
        A = {"M2": b + mt(2) + t, "M3": b + mt(3) + t, "F3": b + df(3, False) + t, "C3": b + df(3, True) + t, "R": b + t}
        order = [["M2", "F3", "F3_aa", "M2_aa", "M3", "C3"], ["M2_aa", "C3", "M3", "F3_aa", "F3", "M2"]]; lp = ["R", "M2", "F3"]
    else:
        b = ["-m", MU] + ("--parallel 4 --flash-attn on --no-context-shift -c 1048576 --cache-ram 22382 -ngl -1 --fit off" if vk else "--parallel 2 --flash-attn on --no-context-shift -c 65536 --fit on").split() + "--metrics --kv-unified --jinja --verbosity 4".split()
        t = ["--chat-template-kwargs", '{"reasoning_effort": "high"}', "--mmproj", P("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")] + (["--ctx-checkpoints", "20"] if vk else []) + ["--load-mode", "none"]
        ch = lambda n: ["--model-draft", P("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"), "--spec-type", "ngram-mod,draft-dflash", "--spec-draft-n-max", str(n)] + NG + ["--spec-draft-n-ubatch", "68"] + ([] if vk else ["--fit-target", "3579"])
        A = {"N": b + ["--spec-default"] + t, "C": b + ch(7) + t, "C3": b + ch(3) + t, "R": b + t}
        order = [["N", "C", "C_aa", "N_aa", "C3"], ["N_aa", "C3", "C_aa", "C", "N"]]; lp = ["R", "N", "C"]; MAIN = ["warm", "d0", "chat", "d16k", "edit"]
if os.environ.get("NO_BALLAST") == "1": bal = None
if be == "vulkan":   # Studio's Vulkan plan: no expert cache, the device named for the target and the drafter
    for k, v in A.items():
        if "--moe-cache-mib" in v: i = v.index("--moe-cache-mib"); del v[i:i + 2]
        v += ["--device", "Vulkan0"] + (["--spec-draft-device", "Vulkan0"] if "--model-draft" in v else [])
L = [dict(arm=n, argv=A[n.split("_")[0]], cells=MAIN, round=r, leg=leg, ballast_free_mib=bal) for r in range(rounds) for n in order[r % 2]]
L += [dict(arm=a + "_lp", argv=A[a], cells=["textlp"], round=0, leg=leg, ballast_free_mib=bal) for a in lp]
json.dump({"server": server, "model_dir": md, "env": {"GGML_HIP_HC_PROMPT_FUSE": "1"} if leg == "qsh" and be == "rocm" else {}, "path_prepend": [lib], "vram": "none" if os.name == "nt" else "amdgpu", "port": 18605, "rounds": 0, "arms": {}, "round_order": {"even": [], "odd": []},
           "opts": {"edit_n": 2, "edit_max": 384, "ready_s": 900, "mix_reps": 1, "lp_n": 1} if leg in ("qsh", "msh") else {"edit_n": 3, "edit_max": 768, "ready_s": 900, "mix_reps": 1, "lp_n": 2}, "fit": {"launches": L}}, open(out, "w"), indent=1)
print(leg, len(L), "launches")
