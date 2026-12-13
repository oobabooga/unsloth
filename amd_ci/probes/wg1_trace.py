#!/usr/bin/env python3
"""WG1 trace: run one test_muon_ddp_ns_gloo mode, record every Newton-Schulz call (input/output hash, phase, rank,
data_ptr % 64). Usage: wg1_trace.py CHECKOUT OUT.json MODE STACK_BYTES|None WORLD"""
import hashlib
import json
import os
import sys


def h(t):
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()[:12]


def wrapped(rank, world, port, out, ns_dtype, stack_bytes, mode, ck, rec):
    sys.path.insert(0, os.path.join(ck, "tests"))
    sys.path.insert(0, ck)
    import test_muon_ddp_ns_gloo as T

    orig = T._load
    log = []
    phase = ["owned"]

    def load(filename = "muon.py"):
        M = orig(filename)
        if filename != "muon.py":
            return M
        ns = M._orthogonalize_owned

        def traced(holder, *a, **k):
            x = holder[0]
            entry = dict(rank = rank, phase = phase[0], shape = list(x.shape), stride = list(x.stride()),
                         align = x.data_ptr() % 64, inp = h(x), contig = x.is_contiguous(),
                         inp_each = [h(x[i]) for i in range(x.shape[0])])
            y = ns(holder, *a, **k)
            entry["out"] = [h(y[i]) for i in range(y.shape[0])]
            entry["out_stride"] = list(y.stride())
            log.append(entry)
            return y

        M._orthogonalize_owned = traced
        return M

    T._load = load
    run0 = T._run

    def run(M_, params, *a, **k):
        phase[0] = "owned" if k.get("distributed_ns") else "local"
        return run0(M_, params, *a, **k)

    T._run = run
    dig0 = T._digest
    digs = []

    def digest(tensors):
        digs.append([h(t) for t in tensors] + [[list(t.shape), list(t.stride())] for t in tensors])
        return dig0(tensors)

    T._digest = digest
    import torch.distributed as dist

    destroy = dist.destroy_process_group

    def d(*a, **k):
        with open(f"{rec}.{rank}.json", "w", encoding = "utf-8") as f:
            json.dump({"log": log, "digs": digs}, f)
        return destroy(*a, **k)

    dist.destroy_process_group = d
    T._worker(rank, world, port, out, ns_dtype, stack_bytes, mode)


if __name__ == "__main__":
    ck, outp, mode, sb, world = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    sb = None if sb == "None" else int(sb)
    sys.path.insert(0, os.path.join(ck, "tests"))
    sys.path.insert(0, ck)
    import torch
    import torch.multiprocessing as mp
    from tests._rendezvous_port import free_port

    q = mp.get_context("spawn").Queue()
    rec = outp + ".rec"
    mp.start_processes(wrapped, args = (world, free_port(), q, torch.float32, sb, mode, ck, rec), nprocs = world,
                       join = True, start_method = "spawn")
    rows = []
    while not q.empty():
        rows.append(q.get(timeout = 5))
    logs = []
    for r in range(world):
        try:
            with open(f"{rec}.{r}.json", encoding = "utf-8") as f:
                d_ = json.load(f)
                logs += d_["log"]
                digs_all = d_["digs"]
                if len(digs_all) >= 2:
                    rows.append({"rank_param_diff": r, "diff": [i for i, (a, b) in enumerate(zip(digs_all[0], digs_all[1])) if a != b]})
        except Exception as e:
            logs.append({"rank": r, "error": repr(e)})
    # per single matrix: input hash -> output hashes seen (rank, phase, stack size, align)
    per = {}
    for e in logs:
        for i, (xi, yi) in enumerate(zip(e.get("inp_each", []), e.get("out", []))):
            per.setdefault((xi, tuple(e["shape"][1:])), []).append((e["rank"], e["phase"], e["shape"][0], e["align"], yi))
    mism = [{"inp": k[0], "shape": k[1], "calls": v} for k, v in per.items() if len({c[-1] for c in v}) > 1]
    own_in = {k for k, v in per.items() if any(c[1] == "owned" for c in v)}
    loc_in = {k for k, v in per.items() if any(c[1] == "local" for c in v)}
    summary = {"rows": [{k: r.get(k) for k in ("rank", "owned", "local", "equal", "owned_calls", "local_calls", "error")} for r in rows if "diff" not in r] + [r for r in rows if "diff" in r],
               "n_calls": len(logs), "n_inputs": len(per), "same_input_diff_output": mism,
               "inputs_owned_not_local": [list(k) for k in sorted(own_in - loc_in, key = str)][:20],
               "inputs_local_not_owned": [list(k) for k in sorted(loc_in - own_in, key = str)][:20],
               "log": logs}
    with open(outp, "w", encoding = "utf-8") as f:
        json.dump(summary, f, indent = 1, default = str)
