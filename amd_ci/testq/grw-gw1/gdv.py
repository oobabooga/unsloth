# TRL's gated delta kernels for a packed tree (Qwen3.5 / Qwen4 GRPO with a shared prompt): Triton's autotune over all configs against fla's measured configs. First call with an empty kernel cache, and the settled call, both ways in turns in one process
import importlib.util, json, os, statistics as st, subprocess, sys, tempfile, time
here = os.path.abspath(__file__)
def load(name, fla):
    import trl.kernels.tree_gated_delta_rule as t
    if not fla and name == "a": m = t
    else:
        spec = importlib.util.spec_from_file_location("trl.kernels." + name, t.__file__); m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
    if fla:
        from unsloth.utils.prefix_grouper_hf import use_fla_autotuner; use_fla_autotuner(m)
    return m
def data(prompt, new, rows, heads, dtype):
    import torch
    n = prompt + new * rows; g = torch.Generator("cuda").manual_seed(1); r = lambda *s: torch.randn(*s, device = "cuda", generator = g)
    lens = [prompt] + [new] * rows; cu = torch.tensor([0] + lens).cumsum(0).int().cuda(); par = torch.tensor([-1] + [0] * rows).int().cuda()
    q, k, v = (r(1, n, heads, 128).to(dtype) for _ in range(3)); return q, k, v, -r(1, n, heads).abs().to(dtype) * .1, torch.sigmoid(r(1, n, heads)).to(dtype), dict(tree_cu_seqlens_q = cu, tree_segment_parents = par, tree_segment_depths = (par >= 0).int(), tree_level_sizes = [1, rows], tree_n_chunks = sum(-(-x // 64) for x in lens))
def step(m, d, T):
    import torch
    q, k, v, g, b, tree = d; x = [y.detach().requires_grad_() for y in (q, k, v, g, b)]
    torch.cuda.synchronize(); t = time.perf_counter(); o = m.tree_chunk_gated_delta_rule(None, *x, use_qk_l2norm_in_kernel = True, **tree)[0]; o.float().square().mean().backward(); torch.cuda.synchronize(); T.append(time.perf_counter() - t); return [o] + [y.grad for y in x]
if len(sys.argv) > 1:
    import unsloth, torch, triton; from triton.runtime.autotuner import Autotuner
    mode = sys.argv[1]; bench = Autotuner._bench; seen = []
    def spy(self, *a, config, **k): r = bench(self, *a, config = config, **k); seen.append((getattr(self.fn, "fn", self.fn).__name__, dict(config.kwargs), config.num_warps, config.num_stages, r if isinstance(r, float) else min(r))); return r
    Autotuner._bench = spy; big = data(224, 256, 8, 16, torch.bfloat16)
    if mode.startswith("cold"):
        m = load("a", mode == "cold_new"); T = []; [step(m, big, T) for _ in range(3)]
        print("COLD", mode, "first call s", round(T[0], 2), "third ms", round(1000 * T[2], 2), "configs timed", len(seen), "card", torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "torch", torch.__version__, "triton", triton.__version__, flush = True)
        from collections import defaultdict; by = defaultdict(list); [by[s[0]].append(s[1:]) for s in seen]
        for n, c in by.items(): b = min(x[3] for x in c); print("KERNEL", mode, n, "|", " ; ".join(f"{x[0] or ''} w{x[1]} s{x[2]} {x[3]:.4f} ({100 * (x[3] / b - 1):+.0f}%)" for x in sorted(c, key = lambda x: x[3])[:12]), flush = True)
    else:
        A, B, A2 = load("a", False), load("b", True), load("c", False)
        for shape in ((224, 256, 8, 16), (224, 48, 8, 16), (512, 1024, 4, 32), (100, 128, 4, 8)):
            d = data(*shape, torch.bfloat16); T = {x: [] for x in "ABC"}; R = {}
            for i in range(130):
                for n, m in (("A", A), ("B", B), ("C", A2)) if i % 2 else (("C", A2), ("B", B), ("A", A)): R[n] = step(m, d, T[n])
            f = lambda n: 1000 * st.median(T[n][30:]); same = all(torch.equal(x, y) for x, y in zip(R["A"], R["B"])); err = max(float((x.float() - y.float()).norm() / y.float().norm()) for x, y in zip(R["B"], R["A"]))
            print("SETTLED", shape, "all configs ms", round(f("A"), 3), "again", round(f("C"), 3), "measured config", round(f("B"), 3), f"gain {100 * (1 - f('B') / min(f('A'), f('C'))):+.2f}% A/A {100 * (f('C') / f('A') - 1):+.2f}%", "same bits", same, "difference", f"{err:.1e}", flush = True)
    sys.exit()
out = os.environ.get("TESTQ_OUT") or "."; bad = 0
for tag in ("cold_all", "cold_new", "settled"):
    log = os.path.join(out, tag + ".log"); env = {**os.environ, "TRITON_CACHE_DIR": tempfile.mkdtemp()}; t = time.time()
    with open(log, "w") as f: rc = subprocess.run([sys.executable, "-u", here, tag], env = env, stdout = f, stderr = subprocess.STDOUT, timeout = 600).returncode
    s = open(log, errors = "replace").read().splitlines(); print("==", tag, "rc", rc, round(time.time() - t), "s", flush = True); [print(x[:1500]) for x in s if x.startswith(("COLD", "KERNEL", "SETTLED"))]; bad |= rc != 0
    if rc: [print("  ", x[:300]) for x in s[-8:]]
print("GDVDONE"); sys.exit(bad)
