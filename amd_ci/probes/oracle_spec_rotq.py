"""Studio RDNA W8A8 activation rotate + int8 quant: packed kernel (rotq_rows_packed) vs the shipped rotq_rows.

    python kernel_oracle.py kernel_oracle_specs/studio_rdna_rotq_packed.py --spec-arg backend=<tree>/studio/backend \\
        --inductor-config emulate_precision_casts=True

ours   = the custom op (torch.ops.unsloth_studio.native_rdna_rotq_rows) as the layers call it: the packed kernel.
golden = rotq_rows on the same card (``_rotq_launch(x, 256, fast=False)``): ours must equal it bit for bit
         (expect="golden"), codes and fp32 row scales as separate cases.
stock  = reference_rotq (eager torch: bf16 / fp16 block matmul, inf-norm, fp64 reciprocal), Inductor-compiled.
ref    = fp64 rotation of the same input (codes: fp64 rotated value / fp64 scale, rounded and clamped).
Shapes: every K the RDNA W8A8 families run (FLUX.3 klein / klein base 3072 / 9216, Z-Image 3840 / 10240, Krea-2
6144 / 16384 / 2560 / 6912, Qwen-Image 3072 / 12288, LTX-2.5 2048 / 4096 / 8192 / 16384) and the groups cap
(128 groups), rows 4176 / 4101 / 17 / 1, bf16 and fp16, heavy-tailed rows, tiny lanes, a zero row, special values.
"""

import sys

KS = (768, 2048, 2560, 3072, 3840, 4096, 6144, 6912, 8192, 9216, 10240, 12288, 16384, 32768)


def cases(args):
    import torch

    sys.path.insert(0, args["backend"])
    sys.path.insert(0, args.get("oracle_dir", "."))
    from core.inference import diffusion_native_w8a8_rdna as rdna
    from core.inference.diffusion_convrot import build_convrot_hadamard

    if not torch.cuda.is_available() or not rdna.prepare():
        raise SystemExit(f"studio_rdna_rotq_packed: needs a ROCm RDNA card where the probe passes ({rdna.state()})")
    if rdna._ROTQ_FAST_OFF:
        raise SystemExit(f"packed kernel is off on this card: {rdna._ROTQ_FAST_OFF}")
    gen = torch.Generator().manual_seed(4321)
    small = args.get("small") == "1"
    ks = (3072, 9216) if small else KS
    rows_list = (4176, 17) if small else (4176, 4101, 17, 1)
    for dtype in (torch.bfloat16, torch.float16):
        tag = "bf16" if dtype == torch.bfloat16 else "fp16"
        for k in ks:
            for m in rows_list:
                if k == 32768 and m == 4176:
                    m = 1040
                x = torch.randn(m, k, generator = gen) * 3
                x[:: max(1, m // 17)] *= 40
                x[:, ::97] *= 1e-4
                x = x.to(dtype)
                if m > 3:
                    x[3] = 0
                yield from _pair(torch, rdna, build_convrot_hadamard, f"{tag}_k{k}_m{m}", x.cuda())
        # special values: signed zeros, subnormals, the smallest normal, large finite values, in every group
        from kernel_oracle import special_values

        sv = special_values(dtype)
        sv = sv[sv.abs() < float(torch.finfo(dtype).max) / 512]  # a group sum must stay finite
        x = (torch.randn(64, 9216, generator = gen) * 2).to(dtype)
        idx = torch.arange(9216)
        x[5] = sv[idx % sv.numel()]
        x[6] = -x[5]
        x[7, ::7] = sv[(idx[::7] * 3) % sv.numel()]
        x[8] = sv[idx % sv.numel()].abs().min()  # a row of one tiny value
        yield from _pair(torch, rdna, build_convrot_hadamard, f"{tag}_special_k9216", x.cuda())


def _pair(torch, rdna, build_h, name, x):
    k = x.shape[1]

    def ours(x = x):
        return rdna.rotq(x, 256)

    def golden(x = x):
        return rdna._rotq_launch(x, 256, fast = False)

    def stock(x = x):
        return rdna.reference_rotq(x, 256)

    h = build_h(256, device = x.device, dtype = torch.float64)
    z = (x.double().reshape(x.shape[0], -1, 256) @ h).reshape(x.shape)
    s = (z.abs().amax(dim = 1, keepdim = True).clamp(min = 1e-12) / 127.0)
    codes = (z / s).round().clamp(-127, 127)
    note = f"bit-exact to rotq_rows (golden); K {k} = {k // 256} groups"
    yield dict(name = f"codes_{name}", ours = lambda: ours()[0].float(), stock = lambda: stock()[0].float(),
               golden = lambda: golden()[0].float(), ref = codes, expect = "golden", inference = True,
               note = note)  # fmt: skip
    yield dict(name = f"scales_{name}", ours = lambda: ours()[1], stock = lambda: stock()[1],
               golden = lambda: golden()[1], ref = s, expect = "golden", inference = True, note = note)  # fmt: skip
