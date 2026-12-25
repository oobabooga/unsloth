"""Chrome trace of torch.profiler -> device time per class, launches, busy time. Works for CUDA and HIP traces."""
import bisect
import collections
import gzip
import json
import re
import sys

ATT = re.compile(r"attn|scaled_dot|flash|sdpa|flex", re.I)
QUANT = re.compile(r"nf4|gguf|dequant|unpack|q4_|iq\d|bnb|4bit|int8_lora", re.I)
MM_OP = re.compile(r"aten::(mm|bmm|matmul|addmm_?|baddbmm|linear|_int_mm|addmv_?|mv)$")
MM_K = re.compile(r"Cijk|gemm|Tensile|gemv", re.I)
LOSS = re.compile(r"log_?softmax|nll|cross_entropy|logsumexp|cce_", re.I)
SKINNY = re.compile(r"skinny", re.I)


def union(iv):
    iv.sort()
    tot, end = 0.0, -1.0
    for s, e in iv:
        if e <= end:
            continue
        tot += e - max(s, end)
        end = e
    return tot


def split(path, vocab, rank, steps):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding = "utf-8") as f:
        ev = json.load(f)["traceEvents"]
    kernels, rt, ops, notes, copies = [], {}, collections.defaultdict(list), [], []
    api = collections.Counter()
    api_us = collections.Counter()
    for e in ev:
        if e.get("ph") != "X":
            continue
        c, a = e.get("cat", ""), e.get("args", {}) or {}
        if c == "kernel":
            kernels.append(e)
        elif c in ("gpu_memcpy", "gpu_memset"):
            copies.append(e)
        elif c.endswith("runtime") or c.endswith("driver"):
            if "correlation" in a:
                rt[a["correlation"]] = e
            api[e["name"]] += 1
            api_us[e["name"]] += e.get("dur", 0)
        elif c == "cpu_op":
            ops[e["tid"]].append(e)
        elif c == "user_annotation":
            notes.append(e)
    ph = [(n["ts"], n["ts"] + n["dur"], n["name"]) for n in notes]
    ph = [p for p in ph if p[2].startswith(("Optimizer.step", "AMDT_"))]
    starts = {}
    for t, l in ops.items():
        l.sort(key = lambda x: x["ts"])
        starts[t] = [x["ts"] for x in l]

    def chain(e):
        """innermost to outer cpu ops around a runtime call."""
        l, s = ops.get(e["tid"]), starts.get(e["tid"])
        if not l:
            return []
        i = bisect.bisect_right(s, e["ts"]) - 1
        out = []
        for j in range(i, max(-1, i - 40), -1):
            o = l[j]
            if o["ts"] + o.get("dur", 0) >= e["ts"]:
                out.append(o)
        return out
    cls = collections.Counter()
    cnt = collections.Counter()
    names = {}
    nomap = 0
    busy = []
    phase_busy = collections.defaultdict(list)
    for k in kernels + copies:
        a = k.get("args", {}) or {}
        d = k.get("dur", 0)
        r = rt.get(a.get("correlation"))
        nomap += r is None
        ch = chain(r) if r else []
        ts = r["ts"] if r else k["ts"]
        phase = "bwd"
        for s, e, n in ph:
            if s <= ts <= e:
                if n.startswith("Optimizer"):
                    phase = "opt"
                    break
                phase = n[5:]
        opn = [o["name"] for o in ch]
        dims = next((o["args"].get("Input Dims") for o in ch if MM_OP.match(o["name"]) and o.get("args")), None)
        name = k["name"]
        flat = [x for dd in (dims or []) if isinstance(dd, list) for x in dd if isinstance(x, int)]
        if k in copies if False else k.get("cat") != "kernel":
            c = "copy"
        elif phase == "opt":
            c = "optimizer"
        elif SKINNY.search(name):
            c = "mm_skinny(base+lora)"
        elif any("scaled_dot_product" in n or "attention" in n.lower() or "flex" in n.lower() for n in opn) or ATT.search(name) or name.startswith("bwd_kernel_d"):
            c = "attention"
        elif QUANT.search(name) or any(QUANT.search(n) for n in opn[:2]):
            c = "quant_kernel"
        elif MM_K.search(name) or dims:
            if vocab in flat:
                c = "head+loss"
            elif rank in flat:
                c = "lora"
            elif any(isinstance(dd, list) and len(dd) >= 3 for dd in (dims or [])) and any("bmm" in n for n in opn):
                c = "attention"
            else:
                c = "base_mm"
        elif LOSS.search(name) or any(LOSS.search(n) for n in opn):
            c = "head+loss"
        else:
            c = "rest"
        cls[(phase, c)] += d
        cnt[(phase, c)] += 1
        key = (phase, c, name[:110], opn[0] if opn else "", str([dd for dd in (dims or []) if dd])[:70])
        n = names.setdefault(key, [0, 0.0])
        n[0] += 1
        n[1] += d
        busy.append((k["ts"], k["ts"] + d))
        phase_busy[phase].append((k["ts"], k["ts"] + d))
    top = sorted(names.items(), key = lambda x: -x[1][1])[:45]
    many = sorted(names.items(), key = lambda x: -x[1][0])[:25]
    f = lambda t: [[*k, n, round(us / 1e3 / steps, 3)] for k, (n, us) in t]
    return {"steps": steps, "busy_ms": round(union(busy) / 1e3 / steps, 3),
            "phase_busy_ms": {p: round(union(v) / 1e3 / steps, 3) for p, v in phase_busy.items()},
            "kernels_per_step": round(len(kernels) / steps, 1), "copies_per_step": round(len(copies) / steps, 1),
            "unmapped": nomap,
            "class_ms": {f"{p}|{c}": [round(v / 1e3 / steps, 3), round(cnt[(p, c)] / steps, 1)] for (p, c), v in cls.most_common()},
            "api": {k: [round(v / steps, 1), round(api_us[k] / 1e3 / steps, 3)] for k, v in api.most_common(14)},
            "phase_wall_ms": {n: round(sum(e - s for s, e, m in ph if m == n) / 1e3 / steps, 2) for n in {p[2] for p in ph}},
            "top_time": f(top), "top_count": f(many)}


if __name__ == "__main__":
    print(json.dumps(split(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])), indent = 1))
