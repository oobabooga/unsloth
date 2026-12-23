"""Do two Radeon cards give the same bytes? python kernel_hash.py STUDIO_BACKEND OUT.json : hashes of the INT8 layer kernels, the fused q/k norm + rotary and the INT8 attention on inputs made on the CPU (seed 0)."""
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import torch
from core.inference import diffusion_native_w8a8_rdna as R, diffusion_int8_attention as I, diffusion_int8_attention_triton as T, video_minimax_h3_qknorm as Q
d = torch.device("cuda:0"); bf = torch.bfloat16; g = torch.Generator().manual_seed(0); H = lambda *t: hashlib.sha256(b"".join(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes() for x in t)).hexdigest()[:16]
out = {"card": torch.cuda.get_device_name(0), "arch": R._card_arch(d), "torch": torch.__version__, "kernels": bool(R.prepare(d)), "state": str(R.state())}
with torch.no_grad():
    for name, n, k in (("qkv", 7168, 5376), ("to_out", 5376, 7168), ("fc1", 28672, 5376), ("fc2", 5376, 14336)):
        x = (torch.randn(2048, k, generator=g) * (torch.rand(1, k, generator=g) * 3 + 0.05)).to(bf); w = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=g); ws = torch.rand(n, 1, generator=g) * 1e-3 + 1e-4
        q, s = R.rotq(x.to(d), 256); y = R.w8a8_mm(q, s, w.to(d), ws.to(d), None, bf); out[name] = {"in": H(x), "codes": H(q, s), "out": H(y)}; del q, s, y
    m = 9000; q, k, v = ((torch.randn(1, m, 56, 128, generator=g) * a).to(bf) for a in (2.0, 2.0, 1.0)); w = (torch.rand(128, generator=g) + 0.5).to(bf); a = torch.rand(m, 128, generator=g) * 6.28
    try: Q.qk_norm_rope_op(); out["qk"] = {"in": H(q, w, a), "out": H(torch.ops.unsloth_h3.qk_norm_rope(q.to(d), w.to(d), a.cos().to(d), a.sin().to(d), 1e-6))}
    except Exception as e: out["qk"] = repr(e)[:300]
    c = {"bm": 64, "bn": 32, "warps": 4, "stages": 1, "pv": "f16_t", "kscale": "tile"}
    for t, e in (("m64", {}), ("m128 vblk", {"bm": 128, "vblk": 1})):
        try: out["attention " + t] = H(T._int8_attention(q.to(d), k.to(d), v.to(d), {**c, **e}))
        except Exception as x: out["attention " + t] = repr(x)[:300]
json.dump(out, open(sys.argv[2], "w"), indent=1); print("KERNEL_HASH", json.dumps(out))
