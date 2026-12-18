#!/usr/bin/env python3
"""Muon optimizer-step microbench on Qwen3 LoRA shapes (float32 weights), this checkout's muon.py loaded by path.
Two arms in one process, 5 interleaved rounds x 30 steps after 10 warm-up steps. Arms differ only by
UNSLOTH_MUON_STACK_APPLY (head: on / off; base: the variable does not exist, so the two arms are an A/A pair).
Also: sha256 of the weights after 10 steps from fixed weights and grads per arm (bitwise check across arms and
states), and the head's engagement counters. JSON to --out."""
import argparse, hashlib, importlib.util, json, os, statistics, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--arms", default = "on,off")
a = ap.parse_args()
res = {"stage": "start"}


def save():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, indent = 1, default = str)


try:
    import torch
    res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip,
                       "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                       "name": torch.cuda.get_device_name(0)}
    path = os.path.join(a.checkout, "unsloth", "optimizers", "muon.py")
    spec = importlib.util.spec_from_file_location("_optm_muon", path)
    M = importlib.util.module_from_spec(spec)
    sys.modules["_optm_muon"] = M
    spec.loader.exec_module(M)
    res["muon_file"] = os.path.abspath(M.__file__)
    res["has_stack_apply"] = hasattr(M, "_STACK_APPLY_CALLS")
    dev = "cuda"

    def shapes(model, r = 16):
        h, q, kv, inter, layers = (2048, 2048, 1024, 6144, 28) if model == "1.7B" else (1024, 2048, 1024, 3072, 28)
        out = []
        for _ in range(layers):
            for o, i in [(q, h), (kv, h), (kv, h), (h, q), (inter, h), (inter, h), (h, inter)]:
                out += [(r, i), (o, r)]
        return out

    def build(sh):
        g = torch.Generator(device = dev).manual_seed(0)
        ps = [torch.nn.Parameter(torch.randn(s, device = dev, generator = g) * 0.02) for s in sh]
        for p in ps:
            p.grad = torch.randn(p.shape, device = dev, generator = g)
        return ps, M.UnslothMuon([{"params": ps, "use_muon": True}], lr = 2e-4, weight_decay = 0.01)

    def setarm(arm):
        os.environ["UNSLOTH_MUON_STACK_APPLY"] = "0" if arm == "off" else "1"

    def steps(opt, n):
        torch.cuda.synchronize()
        out = []
        for _ in range(n):
            t = time.perf_counter()
            opt.step()
            torch.cuda.synchronize()
            out.append(1e3 * (time.perf_counter() - t))
        return out

    arms = a.arms.split(",")
    res["configs"] = {}
    for model in ("0.6B", "1.7B"):
        sh = shapes(model)
        cfg = {"n_params": len(sh), "sha256": {}, "calls": {}}
        for arm in arms:
            setarm(arm)
            if res["has_stack_apply"]:
                for k in M._STACK_APPLY_CALLS:
                    M._STACK_APPLY_CALLS[k] = 0
            ps, opt = build(sh)
            for _ in range(10):
                opt.step()
            torch.cuda.synchronize()
            h = hashlib.sha256()
            for p in ps:
                h.update(p.detach().float().cpu().numpy().tobytes())
            cfg["sha256"][arm] = h.hexdigest()
            cfg["calls"][arm] = dict(M._STACK_APPLY_CALLS) if res["has_stack_apply"] else None
            del ps, opt
        live = {}
        for arm in arms:
            setarm(arm)
            ps, opt = build(sh)
            steps(opt, 10)
            live[arm] = (ps, opt, [])
        for rnd in range(5):
            for arm in (arms if rnd % 2 == 0 else arms[::-1]):
                setarm(arm)
                live[arm][2].append(statistics.median(steps(live[arm][1], 30)))
        cfg["rounds_ms"] = {arm: v[2] for arm, v in live.items()}
        cfg["median_ms"] = {arm: statistics.median(v[2]) for arm, v in live.items()}
        del live
        torch.cuda.empty_cache()
        res["configs"][model] = cfg
        save()
    res["stage"] = "done"
except Exception as e:  # noqa: BLE001
    import traceback
    res["error"] = repr(e)
    res["traceback"] = traceback.format_exc()[-3000:]
save()
