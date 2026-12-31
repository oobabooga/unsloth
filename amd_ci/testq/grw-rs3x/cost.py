# time per launch of Studio's picture kernels with and without the repair of the unsafe dual instructions, A B B A in one process; then one denoising step
import collections, json, os, re, statistics as st, sys, threading, time, types, traceback
sys.path.insert(0, os.environ["STUDIO_BACKEND"]); import torch
from core import _triton_guard as guard
print("GUARD", guard.ensure_triton_builds(), flush = True)
D = sys.modules["_studio_triton_dual_issue"]   # the copy the guard installed: "import unsloth" would be a second one
from triton.runtime import jit as J
split = D.split_unsafe_pairs
def marked(asm): text, a, b = split(asm); return (text + f"\n; REPAIRED {a + b}\n" if a + b else text), a, b
D.split_unsafe_pairs = marked; real_arch, FLAG = D.affected_arch, threading.local(); assert D.install()
D.affected_arch = lambda arch: getattr(FLAG, "on", True) and real_arch(arch)
real, OFF, CAP = J.JITFunction.run, [False], None
def pairs(k):
    k = k.result() if hasattr(k, "result") else k; m = re.search(r"; REPAIRED (\d+)", k.asm["amdgcn"]); return int(m[1]) if m else 0
def run(self, *a, **k):
    if CAP is not None: CAP.append((self, a, k))
    if not OFF[0]: return real(self, *a, **k)
    other = self.__dict__.setdefault("_cost_caches", collections.defaultdict(self.create_binder)); was = self.device_caches; self.device_caches = other; FLAG.on = False
    try: return real(self, *a, **k)
    finally: self.device_caches = was; FLAG.on = True
J.JITFunction.run = run
sync = torch.cuda.synchronize
def block(f, n, off):
    OFF[0] = off; sync(); t = time.perf_counter()
    for _ in range(n): f()
    sync(); t = (time.perf_counter() - t) / n * 1e3; OFF[0] = False; return t
def abba(f, rounds = 14, ms = 40, warm = 3):
    for off in (False, True) * warm: block(f, 2, off)
    n = max(1, int(ms / max(block(f, 3, False), 1e-3))); on, no = [], []
    for r in range(rounds):   # with, without, without, with; the next round the other way
        for off in ((False, True, True, False) if r % 2 == 0 else (True, False, False, True)): (no if off else on).append(block(f, n, off))
    a = [100 * (no[i] / no[i + 1] - 1) for i in range(0, len(no), 2)]
    pair = [100 * ((on[i] + on[i + 1]) / (no[i] + no[i + 1]) - 1) for i in range(0, len(no), 2)]
    q = st.quantiles(pair, n = 4)
    return dict(n = n, with_ms = round(st.median(on), 4), without_ms = round(st.median(no), 4), cost_pct = round(100 * (st.median(on) / st.median(no) - 1), 2), paired_pct = round(st.median(pair), 2), quartiles = [round(q[0], 2), round(q[2], 2)], same_code_pct = round(st.median(map(abs, a)), 2))
def name(f): return getattr(f, "_fn_name", None) or f.fn.__name__
def case(title, f):
    global CAP
    try:
        with torch.no_grad():
            f(); f(); sync(); CAP = []; keep = f(); sync(); got, CAP = CAP, None; done = set(); assert got, "no kernel ran"
            for s, a, k in got:
                key = (name(s), str([tuple(v.shape) if isinstance(v, torch.Tensor) else v for v in a]), str(sorted((x, str(y)) for x, y in k.items() if not isinstance(y, torch.Tensor))))
                if key in done: continue
                done.add(key); go = lambda: s.run(*a, **k); p = pairs(go()); OFF[0] = True; q = pairs(go()); OFF[0] = False
                print("COST", json.dumps(dict(case = title, kernel = name(s), pairs = p, pairs_without = q, **(abba(go) if p else {}))), flush = True)
            if len(got) > 1: print("CALL", json.dumps(dict(case = title, launches = len(got), **abba(f))), flush = True)
    except Exception: CAP, OFF[0] = None, False; print("CASEFAIL", title, traceback.format_exc()[-1500:], flush = True)
dev = torch.device("cuda", 0); bf, fp = torch.bfloat16, torch.float16; torch.manual_seed(0); T0 = time.time()
from core.inference import diffusion_int8_attention_triton as I8T; I8T._fast_launch_ok = lambda: False   # its own launcher would pass the switch by
from core.inference import diffusion_flux2_rope as R, diffusion_rocm_fused as RF, video_minimax_h3_qknorm as Q, diffusion_native_w8a8_rdna as W, diffusion_int8_attention as I8
print("PREPARE", W.prepare(dev), W._STATE.get("broken"), flush = True)
def table(s, d): a = torch.rand(s, d // 2, device = dev) * 60; a = a.repeat_interleave(2, -1); return a.cos(), a.sin()
for side, seq in ((1024, 4096 + 512), (512, 1024 + 512)):
    x = torch.randn(1, seq, 24, 128, device = dev); xb = x.to(bf); c, s = table(seq, 128); w = torch.rand(128, device = dev).add(0.5)
    case(f"rope {side} bf16", lambda: R._kernel()(xb, c, s))
    xf = x.to(fp); case(f"rope {side} fp16", lambda: R._kernel()(xf, c, s))
    h = torch.randn(1, seq, 3072, device = dev, dtype = bf); sc, sh = (torch.randn(1, 3072, device = dev, dtype = bf) for _ in range(2)); case(f"adaln {side}", lambda: RF._adaln_kernel()(h, sc, sh, 1e-6))
    a = torch.rand(seq, 64, device = dev) * 60; a = torch.cat((a, a), -1); c2, s2 = a.cos(), a.sin(); wb = w.to(bf)
    case(f"qk norm rope {side}", lambda: Q._launch(xb, wb, c2, s2, 1e-6)); x2 = torch.cat((xb, xb)); case(f"qk norm rope, two pictures {side}", lambda: Q._launch(x2, wb, c2, s2, 1e-6))
    for k in (3072, 9216):
        y = torch.randn(seq, k, device = dev, dtype = bf); case(f"rotate+quantise {side} K{k}", lambda: W._rotq_launch(y, W._QUANT_CHUNK)); case(f"rotate+quantise, unpacked {side} K{k}", lambda: W._rotq_launch(y, W._QUANT_CHUNK, fast = False))
    for n, k in ((3072, 3072), (18432, 3072), (3072, 9216)):
        xq = torch.randint(-127, 128, (seq, k), device = dev, dtype = torch.int8); xs = torch.rand(seq, 1, device = dev) * 1e-2 + 1e-4; wq = torch.randint(-127, 128, (n, k), device = dev, dtype = torch.int8); ws = torch.rand(n, device = dev) * 1e-2 + 1e-4
        case(f"int8 matmul {side} {n}x{k}", lambda: W._mm_launch(xq, xs, wq, ws, None, bf))
    q, k, v = (torch.randn(1, seq, 24, 128, device = dev, dtype = bf) for _ in range(3)); case(f"int8 attention {side}", lambda: I8._run(q, k, v, "triton"))
    print("AT", round(time.time() - T0), flush = True)
try:
    from diffusers import Flux2Transformer2DModel; import diffusers; from core.inference import diffusion_native_quant as nq, diffusion_int8_attention_dispatch as disp
    with torch.device(dev): m = Flux2Transformer2DModel(num_layers = 2, num_single_layers = 8, num_attention_heads = 24, joint_attention_dim = 7680, guidance_embeds = False)
    m = m.to(bf).eval().requires_grad_(False); pipe = types.SimpleNamespace(transformer = m)
    for side in (1024, 512):
        g = side // 16; ids = torch.cartesian_prod(torch.arange(1), torch.arange(g), torch.arange(g), torch.arange(1)).to(dev); t = torch.zeros(512, 4, device = dev, dtype = ids.dtype); t[:, 3] = torch.arange(512, device = dev)
        kw = dict(hidden_states = torch.randn(1, g * g, 128, device = dev, dtype = bf), encoder_hidden_states = torch.randn(1, 512, 7680, device = dev, dtype = bf), timestep = torch.tensor([0.5], device = dev, dtype = bf), img_ids = ids, txt_ids = t, guidance = None, return_dict = False)
        def step():
            with torch.no_grad(): return m(**kw)
        def one(title):
            global CAP
            step(); step(); CAP = []; step(); got, CAP = CAP, None; c = collections.Counter(name(s) for s, _, _ in got)
            print("STEP", json.dumps(dict(case = f"{title} {side}", diffusers = diffusers.__version__, launches = dict(c), **abba(step, rounds = 12, ms = 1))), flush = True)
        if side == 1024:
            print("FUSED", RF.install_for_pipe(pipe, bf, "cuda"), flush = True); one("16 bit")
            print("INT8", nq.apply_native_weight_quant(m, nq.NATIVE_INT8, filter_fn = lambda mod, n: isinstance(mod, torch.nn.Linear) and "transformer_blocks" in n, act_int8 = True), "ATTENTION", disp.install(pipe, types.SimpleNamespace(device = "cuda", dtype = bf, ordinal = 0), requested = "int8", policy = "on"), flush = True)
        one("int8")
except Exception: OFF[0] = False; print("STEPFAIL", traceback.format_exc()[-2500:], flush = True)
print("MEM", torch.cuda.max_memory_allocated() >> 20, "s", round(time.time() - T0), flush = True)
