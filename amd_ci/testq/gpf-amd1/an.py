# an.py FILE.json ...: seconds and compiles per phase and per kind of work, for the steps 1, 2, 7 and 10
import json, sys, collections
def phase(k, step):
    if step < 0: return "0 load, LoRA, trainer"
    gen = any(x in k for x in (":generate", ".generate", "_generate_single_turn", ":unsloth_generate"))
    vis = any(x in k.lower() for x in ("vision", "visual")) and any(x in k for x in ("VisionModel", "visual", "VisionBlock", "VisionLayer", "VisionTransformer", "get_image_features"))
    if "<engine>" in k or "_engine_run_backward" in k or ".backward" in k: return "5 backward"
    if gen: return "1a generate: vision" if vis else "1b generate: prefill" if "prefill" in k else "1c generate: decode" if any(x in k for x in (":_sample", "._sample", "decode")) else "1d generate: other"
    if "reward" in k: return "2 reward"
    if "compute_loss" in k or "_get_per_token" in k: return "3a loss forward: vision" if vis else "3b loss forward: language"
    if "optimizer" in k or "adamw" in k.lower() or "clip_grad" in k: return "6 optimizer"
    return "7 other"
def work(k):
    if "cudagraph" in k or "_decode_graphs" in k.split(";")[-1]: return "graphs"
    if "benchmark" in k or "autotune" in k.lower(): return "tuning"
    if "triton/compiler" in k or "compiler/compiler" in k or "compiler/backend" in k or "nvidia/compiler" in k: return "kernels"
    if "_inductor/" in k or "codegen/" in k or "compile_fx" in k: return "inductor"
    if "_dynamo/" in k and "eval_frame" not in k.split(";")[-1]: return "dynamo" if any(x in k for x in ("convert_frame", "symbolic_convert", "output_graph")) else "run"
    return "run"
for f in sys.argv[1:]:
    d = json.load(open(f)); tm = {int(a): b for a, b in d["times"].items()}; n = max(tm); tm.setdefault(n + 1, d["end"])
    print("##", d["argv"][1:4], "load", round(d["start"]), "s; seconds per step:", [round(tm[i + 1] - tm[i], 1) for i in sorted(tm) if i + 1 in tm], "peak", round(d["peak"]))
    c = collections.Counter((s, a) for s, a, *_ in d["comp"]); print("compiles per step (dynamo frames, triton kernels in this process):", [(s + 1, c[(s, "dynamo")], c[(s, "triton")]) for s in range(n + 1)])
    for s in (-1, 0, 1, 6, 9):
        t = collections.defaultdict(collections.Counter)
        for a, k, v in d["w"]:
            if a == s: t[phase(k, a)][work(k)] += v
        if t: print(f"-- {'set-up' if s < 0 else 'step ' + str(s + 1)}")
        for q in sorted(t):
            if sum(t[q].values()) >= 0.3: print(f"   {q:28s}{sum(t[q].values()):7.1f}  " + "  ".join(f"{a} {v:.1f}" for a, v in t[q].most_common()))
    print("-- compiled code in step 1"); u = collections.defaultdict(list)
    for s, a, w, at, dur in d["comp"]:
        if s == 0: u[(a, w)].append(dur)
    for (a, w), v in sorted(u.items(), key = lambda x: -sum(x[1]))[:25]: print(f"   {a:7s}{len(v):4d} x {sum(v):7.1f} s  {w}")
