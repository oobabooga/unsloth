"""mlown.py: mainline's own launches for a model, the candidates of the one-round probe (the same rules as box/mkplan_f.py of the Linux boxes)."""
import os
SIDE = {"ink": ("dspark-Inkling-2-Mini-Q8_0.gguf", "draft-dspark", "2"), "g26": ("mtp-gemma-4-26B-A4B-it.gguf", "draft-mtp", "3"), "mg30": ("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "draft-dflash", "3"),
        "nemo": ("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "draft-mtp", "2")}
MOE = {"q4q4", "q4iq3", "g26", "ink", "nemo"}


def candidates(m, main, o, mdir):
    """o = Studio's argv already filtered for mainline; returns {name: argv after the binary}"""
    val = lambda f, d=None: o[o.index(f) + 1] if f in o else d  # noqa: E731
    dr = []
    for f in ("--model-draft", "--spec-type", "--spec-draft-n-max", "--spec-draft-n-ubatch"):
        if f in o: dr += [f, val(f)]
    if val("--spec-type", "").startswith("ngram") or val("--spec-type") == "none": dr = []
    emb = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]; alt = []
    if m in SIDE and os.path.exists(os.path.join(mdir, SIDE[m][0])): alt = ["--model-draft", os.path.join(mdir, SIDE[m][0]), "--spec-type", SIDE[m][1], "--spec-draft-n-max", SIDE[m][2]]
    elif m.startswith("q"): alt = emb
    if not dr: dr, alt = alt, []
    elif m in SIDE or val("--spec-type") == "draft-mtp": alt = []
    com = ["-m", main, "--host", "127.0.0.1", "--port", "18431", "--parallel", val("--parallel", "1"), "--flash-attn", "on", "--no-context-shift", "-c", val("-c", "65536"), "--jinja", "--metrics"]
    for f in ("--threads", "--reasoning", "--chat-template-kwargs", "--verbosity"):
        if f in o: com += [f, val(f)]
    if "--no-mmproj-auto" in o: com += ["--no-mmproj-auto"]
    if "--kv-unified" in o: com += ["--kv-unified"]   # 12-27: same context and same number of chats as ours
    own = {}
    if m in MOE:
        if dr: own["M_c1"] = com + ["--moe-cache-fit"] + dr
        if "--spec-draft-n-max" in dr and dr[dr.index("--spec-draft-n-max") + 1] != "3": _d3 = list(dr); _d3[_d3.index("--spec-draft-n-max") + 1] = "3"; own["M_c1n3"] = com + ["--moe-cache-fit"] + _d3   # 12-30, as in the NVIDIA kit
        own["M_c2"] = com + ["--moe-cache-fit"]
        if alt: own["M_c5"] = com + ["--moe-cache-fit"] + alt
    if dr: own["M_c3"] = com + ["--fit", "on"] + dr
    if m == "q4q4" and "M_c1n3" in own: own["M_c3n3"] = com + ["--fit", "on"] + own["M_c1n3"][-len(dr):]
    own["M_c4"] = com + ["--fit", "on"]
    if m not in MOE and dr and "--spec-draft-n-max" in dr:
        d2 = list(dr); k = d2.index("--spec-draft-n-max") + 1; d2[k] = str({1: 2, 2: 3, 3: 2}.get(int(d2[k]), 3)); own["M_c7"] = com + ["--fit", "on"] + d2
    return own
