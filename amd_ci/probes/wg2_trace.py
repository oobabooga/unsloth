#!/usr/bin/env python3
"""WG2 diag: Muon FSDP2 owner row shards vs single process on CPU gloo. Records every weight add (target, update values,
strides, alpha, pre-add weight) on both sides, then compares per weight per step. usage: wg2_trace.py CHECKOUT OUT.json"""
import json, multiprocessing, os, sys, tempfile, traceback
from pathlib import Path


def worker(rank, world, port, out, ck):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), CUDA_VISIBLE_DEVICES = "")
        sys.path.insert(0, os.path.join(ck, "tests"))
        import torch
        torch.set_num_threads(1)
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor
        import importlib.util
        spec = importlib.util.spec_from_file_location("_m", os.path.join(ck, "unsloth", "optimizers", "muon.py"))
        M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
        T = importlib.util.spec_from_file_location("_t", os.path.join(ck, "tests", "test_muon_fsdp2_owner_gloo.py"))
        TM = importlib.util.module_from_spec(T); T.loader.exec_module(TM)
        dist.init_process_group("gloo", rank = rank, world_size = world)
        mesh = init_device_mesh("cpu", (world,))
        whole = [torch.nn.Parameter(p.clone()) for p in TM._params()]
        shards = [torch.nn.Parameter(distribute_tensor(p.clone(), mesh, [Shard(0)])) for p in TM._params()]
        kw = dict(lr = TM.LR, weight_decay = TM.WD, momentum = TM.MOMENTUM, nesterov = True)
        ref, sh = M.UnslothMuon(TM._groups(whole), **kw), M.UnslothMuon(TM._groups(shards), **kw)
        ptrs = {p.data_ptr(): ("whole", i) for i, p in enumerate(whole)}
        ptrs.update({M._local_of(p).data_ptr(): ("sharded", i) for i, p in enumerate(shards)})
        rec, muls = [], []
        fa, ad, fm = torch._foreach_add_, torch.Tensor.add_, torch._foreach_mul_

        def note(kind, t, o, kwargs):
            if t.data_ptr() in ptrs and torch.is_tensor(o):
                rec.append((kind, ptrs[t.data_ptr()], t.detach().clone(), o.detach().clone(), o.stride(),
                            kwargs.get("alpha"), list(t.stride())))

        def rfa(ts, os_, *a, **k):
            if isinstance(os_, (list, tuple)):
                for t, o in zip(ts, os_):
                    note("foreach_add", t, o, k)
            return fa(ts, os_, *a, **k)

        def rad(self, o, *a, **k):
            note("add_", self, o, k)
            return ad(self, o, *a, **k)

        def rfm(ts, f, *a, **k):
            for t in ts:
                if t.data_ptr() in ptrs:
                    muls.append((ptrs[t.data_ptr()], repr(f) if not torch.is_tensor(f) else (str(f.dtype), f.item())))
            return fm(ts, f, *a, **k)

        torch._foreach_add_, torch.Tensor.add_, torch._foreach_mul_ = rfa, rad, rfm
        steps = []
        for step in range(3):
            gs = TM._grads(step)
            for p, g in zip(whole, gs):
                p.grad = g.clone()
            for p, g in zip(shards, gs):
                p.grad = distribute_tensor(g.clone(), mesh, p.placements)
            rec.clear(); muls.clear(); ref.step(); rw, mw = list(rec), list(muls)
            rec.clear(); muls.clear(); sh.step(); rs, ms = list(rec), list(muls)
            info = []
            for i, (pw, ps) in enumerate(zip(whole, shards)):
                if pw.ndim < 2:
                    continue
                if pw.ndim == 3:
                    info.append(dict(i = i, shape = list(pw.shape), equal_after = torch.equal(
                        pw.detach()[M._row_spans(pw.shape[0], world)[rank][0]:M._row_spans(pw.shape[0], world)[rank][1]],
                        M._local_of(ps).detach())))
                    continue
                lo, hi = M._row_spans(pw.shape[0], world)[rank]
                eq = torch.equal(pw.detach()[lo:hi], M._local_of(ps).detach())
                w = [r for r in rw if r[1] == ("whole", i)]
                s = [r for r in rs if r[1] == ("sharded", i)]
                d = dict(i = i, shape = list(pw.shape), rows = [lo, hi], equal_after = eq, n_whole = len(w), n_sh = len(s),
                         mul_whole = [m[1] for m in mw if m[0] == ("whole", i)],
                         mul_sh = [m[1] for m in ms if m[0] == ("sharded", i)])
                if w and s:
                    W, S = w[-1], s[-1]
                    d.update(kind = [W[0], S[0]], strides = [list(W[4]), list(S[4])], tstrides = [W[6], S[6]],
                             alpha = [W[5], S[5]], pre_equal = torch.equal(W[2][lo:hi], S[2]),
                             update_equal = torch.equal(W[3][lo:hi], S[3]))
                    al = S[5]
                    if d["pre_equal"] and al is not None:
                        u = W[3][lo:hi]
                        wf = W[2].clone(); fa([wf], [W[3]], alpha = W[5])
                        variants = {
                            "strided_rows": (S[2].clone(), u),
                            "contig": (S[2].clone(), u.contiguous()),
                            "colmajor_own": (S[2].clone(), u.T.contiguous().T),
                            "shard_update": (S[2].clone(), S[3]),
                        }
                        for name, (t, o) in variants.items():
                            fa([t], [o], alpha = al)
                            d["micro_" + name] = torch.equal(wf[lo:hi], t)
                        t = W[2].clone(); ad(t, W[3], alpha = W[5])
                        d["micro_whole_foreach_vs_add"] = torch.equal(wf, t)
                        t = S[2].clone(); ad(t, S[3], alpha = al)
                        d["micro_shard_add_vs_whole"] = torch.equal(wf[lo:hi], t)
                bw, bs = ref.state[pw].get("momentum_buffer"), sh.state[ps].get("momentum_buffer")
                if torch.is_tensor(bw) and bs is not None:
                    d["buf_equal"] = torch.equal(bw[lo:hi], M._local_of(bs))
                info.append(d)
            steps.append(info)
        Path(out, f"r{rank}.json").write_text(json.dumps(steps, default = str))
        dist.destroy_process_group()
    except BaseException:
        Path(out, f"r{rank}.err").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    ck, outf = sys.argv[1], sys.argv[2]
    world = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    tmp = tempfile.mkdtemp()
    ctx = multiprocessing.get_context("spawn")
    ps = [ctx.Process(target = worker, args = (r, world, port, tmp, ck)) for r in range(world)]
    [p.start() for p in ps]
    [p.join(600) for p in ps]
    res = {}
    for r in range(world):
        for ext in ("json", "err"):
            f = Path(tmp, f"r{r}.{ext}")
            if f.exists():
                res[f"r{r}_{ext}"] = json.loads(f.read_text()) if ext == "json" else f.read_text()[-3000:]
    Path(outf).write_text(json.dumps(res, indent = 1))
