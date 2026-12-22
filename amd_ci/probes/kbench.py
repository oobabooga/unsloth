"""H3-video attention kernel bench: python kbench.py TREE_BACKEND OUT.jsonl [--rows 15431,...] [--cap CAPTURE_DIR] [--quick]
Times are whole calls (layout, quantisation, kernel) from bf16 [1, S, 56, 128] views to a bf16 [1, S, 56, 128] output."""
import argparse, json, os, sys, time, glob, traceback
ap = argparse.ArgumentParser(); ap.add_argument("tree"); ap.add_argument("out"); ap.add_argument("--rows", default = "15431,16384,16385")
ap.add_argument("--cap", default = ""); ap.add_argument("--rounds", type = int, default = 7); ap.add_argument("--only", default = ""); ap.add_argument("--nohip", action = "store_true")
a = ap.parse_args(); sys.path.insert(0, a.tree); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from core.inference import diffusion_int8_attention as I8, diffusion_int8_attention_triton as T
assert T.__file__.startswith(os.path.realpath(a.tree)) or T.__file__.startswith(a.tree), T.__file__
dev = torch.device("cuda:0"); H, D = 56, 128; bf = torch.bfloat16
fh = open(a.out, "a")
def emit(**r): fh.write(json.dumps(r) + "\n"); fh.flush(); print(json.dumps(r), flush = True)
arch = I8._gfx_arch(0)
emit(kind = "env", arch = arch, torch = torch.__version__, triton = T.triton.__version__, name = torch.cuda.get_device_name(0), native_kernels = str(torch.backends.cuda.flash_sdp_enabled()))
def sdpa(q, k, v, be = None, rep = ""):
    q, k, v = (x.permute(0, 2, 1, 3) for x in (q, k, v))
    if "q" in rep: q = q.contiguous()
    if "k" in rep: k, v = k.contiguous(), v.contiguous()
    if be is None: o = F.scaled_dot_product_attention(q, k, v)
    else:
        with sdpa_kernel(be): o = F.scaled_dot_product_attention(q, k, v)
    return o.permute(0, 2, 1, 3).contiguous()
def c(bm, bn, w, pv, vb = 0, st = 1, **kw): return {"bm": bm, "bn": bn, "warps": w, "stages": st, "pv": pv, "kscale": "tile", **({"vblk": 1} if vb else {}), **kw}
CF = {"tri_short(today)": c(64, 32, 4, "f16_t"), "tri_long1151": c(128, 32, 8, "f16_t", 1)}
for bm, w in ((64, 4), (128, 8), (128, 4), (256, 8), (64, 2), (32, 2)):
    for bn in (32, 64):
        for pv in ("f16_t", "fp8_t"):
            for vb in (0, 1): CF[f"tri_{pv}_m{bm}_n{bn}_w{w}_vb{vb}"] = c(bm, bn, w, pv, vb)
CF["tri_int8_t_m128"] = c(128, 32, 8, "int8_t"); CF["tri_half_t_m128"] = c(128, 32, 8, "half_t", 1)
ARMS = {"native": lambda q, k, v: sdpa(q, k, v), "flash": lambda q, k, v: sdpa(q, k, v, SDPBackend.FLASH_ATTENTION), "efficient": lambda q, k, v: sdpa(q, k, v, SDPBackend.EFFICIENT_ATTENTION),
        "native_repackQ": lambda q, k, v: sdpa(q, k, v, None, "q"), "native_repackQKV": lambda q, k, v: sdpa(q, k, v, None, "qk")}
try:
    from diffusers.models.attention_dispatch import dispatch_attention_fn as DF
    ARMS["studio_dispatch"] = lambda q, k, v: DF(q, k, v, backend = "native").contiguous()
except Exception as e: emit(kind = "warn", what = "dispatch", err = repr(e)[:200])
for n, cf in CF.items(): ARMS[n] = lambda q, k, v, cf = cf: T._int8_attention(q, k, v, cf)
sage = None
if not a.nohip:
    try:
        import hip_sage; t = time.time(); sage = hip_sage.Sage(arch); emit(kind = "hip", compile_s = sage.compile_s, total_s = round(time.time() - t, 2), bytes = len(sage.code)); ARMS["hip_sage2"] = lambda q, k, v: sage(q, k, v)
    except Exception as e: emit(kind = "hip", error = repr(e)[:1500], tb = traceback.format_exc()[-800:])
def ms(fn, rounds):
    ts = []
    for _ in range(rounds):
        x, y = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        x.record(); o = fn(); y.record(); y.synchronize(); ts.append(x.elapsed_time(y)); del o
    ts.sort(); return ts[len(ts) // 2], ts[0], ts[-1]
REF_ROWS = 384
def ref(q, k, v):
    idx = torch.linspace(0, q.shape[1] - 1, REF_ROWS).long().to(dev); out = []
    for h in range(H):
        s = q[0, idx, h].double() @ k[0, :, h].double().T / D ** 0.5
        out.append(torch.softmax(s, -1) @ v[0, :, h].double())
    return idx, torch.stack(out, 1)
def acc(o, idx, r):
    e = o[0, idx].double(); d = e - r
    return dict(rel_l2 = float(d.norm() / r.norm()), rel_l1 = float(d.abs().mean() / r.abs().mean()), cos = float(F.cosine_similarity(e.flatten(), r.flatten(), dim = 0)), worst_head_l2 = float((d.pow(2).sum((0, 2)).sqrt() / r.pow(2).sum((0, 2)).sqrt()).max()), finite = bool(torch.isfinite(o).all()))
def run(name, q, k, v, tag, timing = True):
    try:
        fn = lambda: ARMS[name](q, k, v)
        t = time.time(); o = fn(); torch.cuda.synchronize(); first = time.time() - t
        base = torch.cuda.memory_allocated() - o.numel() * 2; torch.cuda.reset_peak_memory_stats(); del o; o = fn(); peak = torch.cuda.max_memory_allocated() - base
        m = ms(fn, 1 if not timing else a.rounds)
        return o, dict(kind = "arm", tag = tag, arm = name, S = q.shape[1], ms = round(m[0], 2), lo = round(m[1], 2), hi = round(m[2], 2), first_s = round(first, 2), call_peak_mib = round(peak / 2**20, 1))
    except Exception as e:
        torch.cuda.empty_cache(); return None, dict(kind = "arm", tag = tag, arm = name, S = q.shape[1], error = repr(e)[:400])
pick = [x for x in ARMS if not a.only or any(s in x for s in a.only.split(","))]
rows = [int(x) for x in a.rows.split(",")]; best = {}
with torch.no_grad():
    for n_, S in enumerate(rows):
        q, k, v = I8.probe_inputs(dev, bf, S, H, D); idx, r = ref(q, k, v)
        todo = pick if n_ == 0 else [x for x in pick if x in keep]
        res = {}
        for name in todo:
            o, rec = run(name, q, k, v, "probe")
            if o is not None: rec.update(acc(o, idx, r)); res[name] = rec["ms"]
            del o; emit(**rec)
        if n_ == 0:
            keep = {x for x in pick if not x.startswith("tri_")} | {"tri_short(today)", "tri_long1151"} | set(sorted((x for x in res if x.startswith("tri_")), key = res.get)[:6])
        # interleaved finals: mirrored order, drift shows as the native spread
        fin = [x for x in ("studio_dispatch", "native", "flash", "native_repackQ", "hip_sage2", "tri_short(today)", "tri_long1151", *sorted((x for x in res if x.startswith("tri_")), key = res.get)[:4]) if x in res]; fin = list(dict.fromkeys(fin)); tt = {x: [] for x in fin}
        for rnd in range(6):
            for x in (fin if rnd % 2 == 0 else fin[::-1]): tt[x].append(ms(lambda: ARMS[x](q, k, v), 3)[0])
        emit(kind = "final", S = S, ms = {x: [round(y, 2) for y in sorted(t)] for x, t in tt.items()})
        if n_ == 0:  # one to_qkv output, chunked: token stride 3 * 7168
            z = torch.stack((q, k, v), 2).flatten(3).flatten(2); vq, vk, vv = (x.unflatten(-1, (H, D)) for x in z.chunk(3, -1)); assert not vq.is_contiguous()
            for x in fin:
                o, rec = run(x, vq, vk, vv, "strided_qkv")
                if o is not None: rec.update(acc(o, idx, r))
                del o; emit(**rec)
            del z, vq, vk, vv
            # norm + rope: Studio's stock chain against the fused HIP preparation
            try:
                w = torch.rand(D, device = dev, dtype = bf) + 0.5; ang = torch.rand(S, 60, device = dev) * 6.28; ang = torch.cat((ang, ang), -1); cs, sn = ang.cos().to(bf), ang.sin().to(bf); eps = 1e-5
                def rope(x):
                    y = x[..., :120]; x1, x2 = y.chunk(2, -1); y = y * cs[None, :, None] + torch.cat((-x2, x1), -1) * sn[None, :, None]; return torch.cat((y, x[..., 120:]), -1).contiguous()
                chain = lambda: (rope(F.rms_norm(q, (D,), w, eps)), rope(F.rms_norm(k, (D,), w, eps)))
                comp = torch.compile(chain); comp()
                emit(kind = "norm_rope", eager_ms = ms(chain, 7)[0], compiled_ms = ms(comp, 7)[0])
                if sage:
                    def ex(x):
                        x = x.double(); x = x / (x.pow(2).mean(-1, keepdim = True) + eps).sqrt() * w.double(); y = x[..., :120]; x1, x2 = y.chunk(2, -1); return torch.cat((y * cs.double()[None, :, None] + torch.cat((-x2, x1), -1) * sn.double()[None, :, None], x[..., 120:]), -1)
                    pass
                    nq, nk = chain(); fused = lambda: sage(q, k, v, (w, w, cs, sn, eps)); o = fused()
                    sep = sage(nq, nk, v); t0 = torch.linspace(0, S - 1, 256).long().to(dev); rr = []
                    for h in range(H):
                        pass
                        def one(x, sel):
                            y = x[0, sel, h].double() if sel is not None else x[0, :, h].double(); y = y / (y.pow(2).mean(-1, keepdim = True) + eps).sqrt() * w.double(); C_, S_ = (cs, sn) if sel is None else (cs[sel], sn[sel]); z = y[:, :120]; x1, x2 = z.chunk(2, -1); return torch.cat((z * C_.double() + torch.cat((-x2, x1), -1) * S_.double(), y[:, 120:]), -1)
                        rr.append(torch.softmax(one(q, t0) @ one(k, None).T / D ** 0.5, -1) @ v[0, :, h].double())
                    rr = torch.stack(rr, 1)
                    emit(kind = "hip_fused", ms = ms(fused, 7), sep_attn_ms = ms(lambda: sage(nq, nk, v), 7), fused_acc = acc(o, t0, rr), sep_acc = acc(sep, t0, rr), native_acc = acc(sdpa(nq, nk, v), t0, rr))
                    del o, sep, nq, nk
            except Exception as e: emit(kind = "norm_rope", error = repr(e)[:300], tb = traceback.format_exc()[-900:])
        del q, k, v, r; torch.cuda.empty_cache()
    for f in sorted(glob.glob(os.path.join(a.cap, "*.pt"))) if a.cap else []:  # real q / k / v of a render
        q, k, v = (x.to(dev) for x in torch.load(f)); idx, r = ref(q, k, v)
        for name in [x for x in pick if x in keep]:
            o, rec = run(name, q, k, v, os.path.basename(f), timing = False)
            if o is not None: rec.update(acc(o, idx, r)); rec["v_peak_over_std"] = round(float((v.float().abs().amax(1) / v.float().std(1)).max()), 1)
            del o; emit(**rec)
        del q, k, v; torch.cuda.empty_cache()
print("KBENCH_DONE")
