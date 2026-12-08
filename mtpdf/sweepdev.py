#!/usr/bin/env python3
"""sweepdev.py --bin LLAMA_SERVER --model SHARD1 --dq8 Q8_0.gguf --dq4 Q4_K_M.gguf --out DIR [--ctx 131072] [--arms a,b,...] [--rounds 2]
DFlash2 draft-length sweep vs MTP on Qwen4-35B-A3B (new MTP head), Studio-like template argv (4 slots, --fit on, --kv-unified,
-ub 1024, --fit-target 1216; no --moe-cache-mib). Arms: MTP-n2, MTP-n3, DF8-n3/5/7/10 (drafter Q8_0), DF4-n3/5/7 (Q4_K_M),
AA-DF8-n7 (A/A repeat). Greedy, 2 rotated rounds, a fresh server per arm and round. Prompts per launch: chat1, chat2, code1,
code2, reason1, reason2 (d0), copy (3.5K-token file rewrite) and d16k (~16K-token fill + story), MTPB_NOUT tokens out each
(default here 256). Writes DIR/summ.md (per category decode tok/s median over rounds, tokens per pass, drafts / accepted, text heads)
and ends with === SWEEPDEV DONE ===. Standard library only; import-safe."""
import argparse, json, os, random, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MTPB_NOUT", "256")
import mtpbench  # noqa: E402
import detect_mtp_version as dv  # noqa: E402

ALL = ["MTP-n2", "MTP-n3", "DF8-n3", "DF8-n5", "DF8-n7", "DF8-n10", "DF4-n3", "DF4-n5", "DF4-n7", "AA-DF8-n7"]
CATS = [("chat", ("chat1", "chat2")), ("code", ("code1", "code2")), ("reason", ("reason1", "reason2")), ("copy", ("copy",)),
        ("d16k", ("d16k",))]


def copy_text(seed=500, n_tok=3500):
    rnd = random.Random(seed)
    vocab = ("def class return import self value index buffer tensor layer expert cache prompt token decode result config device "
             "memory stream kernel batch offset length update check error state queue thread worker file path read write open close "
             "parse format string number list dict append extend sort filter map").split()
    out, chars, i = [], 0, 0
    while chars < n_tok * 3.1:
        i += 1
        f = "_".join(rnd.choice(vocab) for _ in range(2))
        line = "    def %s_%d(self, %s, %s):\n        return self.%s(%s) + %d\n" % (
            f, i, rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.randint(0, 9999))
        out.append(line); chars += len(line)
    return "File util.py:\nclass Util:\n" + "".join(out) + "\nRewrite util.py in full, adding a one-line docstring to every function."


def summarize(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "p", "rows.jsonl")) if l.strip()]
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    L = ["| arm | " + " | ".join(c for c, _ in CATS) + " | tokens/pass " + " / ".join(c for c, _ in CATS) + " | drafts / accepted | fails |",
         "|---" * (len(CATS) + 4) + "|"]
    for a in arms:
        R = [r for r in rows if r["arm"] == a and r.get("status") == "ok"]
        cells, tpp = [], []
        for c, ps in CATS:
            per = []
            for rnd in sorted({r["round"] for r in R}):
                x = [r for r in R if r["round"] == rnd and r["prompt"] in ps and r.get("dec_s")]
                if x:
                    per.append(sum(r["n"] - 1 for r in x) / sum(r["dec_s"] for r in x))
            cells.append(("%.1f [%s]" % (statistics.median(per), "/".join("%.1f" % v for v in per))) if per else "-")
            x = [r for r in R if r["prompt"] in ps]
            n = sum(r.get("srv_n") or r["n"] for r in x); acc = sum(r.get("draft_acc") or 0 for r in x)
            tpp.append("%.2f" % (n / max(1, n - acc)) if x else "-")
        fails = len([r for r in rows if r["arm"] == a and r.get("status") != "ok"])
        L.append("| %s | %s | %s | %d / %d | %d |" % (a, " | ".join(cells), " / ".join(tpp), sum(r.get("draft_n") or 0 for r in R),
                                                    sum(r.get("draft_acc") or 0 for r in R), fails))
    sha = {}
    for r in rows:
        if r.get("status") == "ok":
            sha.setdefault(r["arm"], {})[(r["round"], r["prompt"])] = r.get("sha")
    for aa in [x for x in sha if x.startswith("AA-") and x[3:] in sha]:
        k = sha[aa[3:]]
        L.append("\nA/A text identity %s vs %s: %d/%d" % (aa[3:], aa, sum(k[x] == sha[aa].get(x) for x in k), len(k)))
    L.append("\nText heads (round 0, code1 / copy / d16k):")
    for r in rows:
        if r.get("status") == "ok" and r["round"] == 0 and r["prompt"] in ("code1", "copy", "d16k"):
            L.append("- %s %s: %r" % (r["arm"], r["prompt"], (r.get("text") or "")[:160]))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    for k in ("--bin", "--model", "--dq8", "--dq4", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--ctx", default="131072")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--arms", default=",".join(ALL))
    ap.add_argument("--extra", default="", help="extra llama-server args, space separated (e.g. '-dev Vulkan0')")
    ap.add_argument("--ready-s", type=int, default=1500)
    ap.add_argument("--summ-only", action="store_true")
    a = ap.parse_args()
    if a.summ_only:
        s = summarize(a.out); open(os.path.join(a.out, "summ.md"), "w", encoding="utf-8").write(s); print(s); return
    os.makedirs(a.out, exist_ok=True)
    v = dv.classify(a.model)
    if v == "no-mtp-tensor" and "-00001-of-" in a.model:  # blk.40 can sit in shard 2
        v = dv.classify(a.model.replace("-00001-of-", "-00002-of-"))
    print("detect model:", v, a.model, flush=True)
    if v != "new":
        sys.exit("DETECT_FAIL")
    for p in (a.dq8, a.dq4):
        if not os.path.isfile(p):
            sys.exit("MISSING " + p)
    base = ["--host", "127.0.0.1", "--port", "18431", "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", a.ctx,
            "--ubatch-size", "1024", "--fit", "on", "--metrics", "--kv-unified", "--fit-target", "1216", "--jinja", "--verbosity", "4",
            "--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": true}'] + a.extra.split()

    def spec(name):
        n = name.split("-n")[1]
        if name.startswith("MTP"):
            return ["--spec-type", "draft-mtp", "--spec-draft-sampling", "probabilistic", "--spec-draft-n-max", n]
        return ["--spec-type", "draft-dflash", "--model-draft", a.dq4 if "DF4" in name else a.dq8, "--spec-draft-n-max", n]

    names = [x for x in a.arms.split(",") if x]
    arms = [{"name": n, "cmd": [a.bin, "-m", a.model] + base + spec(n), "port": 18431, "sampling": "greedy", "ready_s": a.ready_s}
            for n in names]
    json.dump({"rounds": a.rounds, "arms": arms}, open(os.path.join(a.out, "plan.json"), "w"), indent=1)
    for n in ("MTP-n2", "DF8-n7"):
        if n in names:
            print("argv %s:" % n, " ".join(arms[names.index(n)]["cmd"]), flush=True)
    mtpbench.PROMPTS.append(("copy", copy_text()))
    mtpbench.run(os.path.join(a.out, "plan.json"), os.path.join(a.out, "p"))
    s = summarize(a.out)
    open(os.path.join(a.out, "summ.md"), "w", encoding="utf-8").write(s)
    print(s)
    print("=== SWEEPDEV DONE ===", flush=True)


if __name__ == "__main__":
    main()
