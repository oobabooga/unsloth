"""8-bit AdamW of Unsloth's bitsandbytes stand-in: one launch for all weights against one launch per weight, from the test's own sequence.
Says which weight / state differs, by how many float steps (ulp), and how far each route is from a float64 step. argv: OUT [--cpu]"""
import importlib.util, json, os, sys
os.environ.update(UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_QUIET = "1")
import torch
CPU = "--cpu" in sys.argv
root = next(p for p in sys.path if p and os.path.isdir(os.path.join(p, "unsloth", "bnb_shim")))
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", os.path.join(root, "unsloth", "bnb_shim", "__init__.py"))
shim = importlib.util.module_from_spec(spec); spec.loader.exec_module(shim)
assert shim.install()
import bitsandbytes as bnb
if not CPU: from unsloth.kernels import adam8bit_blockwise as K
dev = "cpu" if CPU else "cuda"
r = {"tree": root, "torch": torch.__version__, "hip": torch.version.hip, "arch": None if CPU else getattr(torch.cuda.get_device_properties(0), "gcnArchName", torch.cuda.get_device_name(0)),
     "exact": None if CPU else K._EXACT}
HALF = torch.bfloat16 if CPU or torch.version.hip or torch.cuda.get_device_capability()[0] >= 8 else torch.float16
SPECS = [((300, 257), HALF), ((4097,), HALF), ((64, 64), torch.float32), ((300,), torch.float32), ((5000,), torch.float16), ((1,), torch.float32), ((70001,), torch.float32)]
name = lambda i: f"w{i} {str(SPECS[i][1])[6:]} {SPECS[i][0]}"


def steps_apart(a, b):
    """distance in representable values"""
    if a.dtype == torch.uint8: return (a.int() - b.int()).abs()
    t = {4: torch.int32, 2: torch.int16}[a.element_size()]
    x, y = (z.contiguous().view(t).long() for z in (a, b))
    m = 1 << (a.element_size() * 8 - 1)
    x, y = (torch.where(z < 0, -(z + m), z) for z in (x, y))
    return (x - y).abs()


def make():
    g0 = torch.Generator(device = dev).manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(s, generator = g0, device = dev).to(d)) for s, d in SPECS]
    return g0, ps, bnb.optim.AdamW8bit([{"params": ps[:4], "weight_decay": 0.1}, {"params": ps[4:], "lr": 3e-3, "weight_decay": 0.0}], lr = 1e-3)


def feed(g0, ps, t):
    for i, p in enumerate(ps):
        skip = (i == 1 and t % 4 == 0) or (i == 0 and t == 1)
        p.grad = None if skip else torch.randn(p.shape, generator = g0, device = dev).to(p.dtype)


def step(opt, multi):
    os.environ["UNSLOTH_BNB_SHIM_MULTI_TENSOR"] = "1" if multi else "0"
    opt.step()


def compare(ps, opt, qs, opt2):
    out = {}
    for i, (p, q) in enumerate(zip(ps, qs)):
        pairs = {"weight": (p.data, q.data), **{k: (v, opt2.state[q][k]) for k, v in opt.state[p].items() if torch.is_tensor(v) and v.numel()}}
        for k, (a, b) in pairs.items():
            if a.shape != b.shape or a.dtype != b.dtype: out[f"{name(i)} {k}"] = "shape / dtype differ"; continue
            if torch.equal(a, b): continue
            d = steps_apart(a.flatten(), b.flatten())
            out[f"{name(i)} {k}"] = {"differ": int((d > 0).sum()), "of": d.numel(), "max_steps": int(d.max()), "max_abs": float((a.float() - b.float()).abs().max())}
    return out


# 1) the test's sequence, compared after every step
ga, pa, oa = make(); gb, pb, ob = make()
r["per_step"] = {}
for t in range(1, 13):
    for g0, ps, o, multi in ((ga, pa, oa, True), (gb, pb, ob, False)):
        feed(g0, ps, t)
        if t == 7: o.load_state_dict(o.state_dict())
        o.param_groups[0]["lr"] = 1e-3 * (1 - t / 13)
        step(o, multi)
    r["per_step"][t] = compare(pa, oa, pb, ob)
r["same_as_the_test"] = not r["per_step"][12]
r["routes"] = [oa.__dict__.get("_unsloth_multi_tensor_steps", 0), ob.__dict__.get("_unsloth_multi_tensor_steps", 0)]


# 2) one step from one identical state: no accumulation. Weights and moments of the 32-bit-state fp32 weight against float64
def sync_state():
    with torch.no_grad():
        for p, q in zip(pa, pb):
            q.copy_(p)
            for k, v in oa.state[p].items():
                if torch.is_tensor(v): ob.state[q][k].copy_(v)
                else: ob.state[q][k] = v
one = {}
gb.set_state(ga.get_state())
f32 = lambda x: float(torch.tensor(x, dtype = torch.float32))
for t in range(13, 19):
    sync_state(); assert not compare(pa, oa, pb, ob)
    feed(ga, pa, t); feed(gb, pb, t)
    i = 3; p = pa[i]; before = {k: v.double().clone() for k, v in oa.state[p].items() if torch.is_tensor(v)}; w0, g = p.data.double().clone(), p.grad.double().clone()
    step(oa, True); step(ob, False)
    one[t] = compare(pa, oa, pb, ob)
    n = oa.state[p]["step"]; n = int(n); lr, wd = f32(oa.param_groups[0]["lr"]), f32(0.1)
    b1, b2, eps = f32(0.9), f32(0.999), f32(1e-8)
    s1 = before["state1"] * b1 + (1 - b1) * g; s2 = before["state2"] * b2 + (1 - b2) * g * g
    c2 = (1 - b2 ** n) ** 0.5
    w = w0 * (1 - lr * wd) + (-lr * c2 / (1 - b1 ** n)) * s1 / (s2.sqrt() + c2 * eps)
    one[f"{t} float64 distance, all / one by one"] = {k: [int(steps_apart(x.flatten(), ref.float().flatten()).max()) for x in (u, v)] for k, u, v, ref in
        (("weight", p.data, pb[i].data, w), ("state1", oa.state[p]["state1"], ob.state[pb[i]]["state1"], s1), ("state2", oa.state[p]["state2"], ob.state[pb[i]]["state2"], s2))}
r["one_step"] = one
r["one_step_same"] = all(not v for k, v in one.items() if isinstance(k, int))
json.dump(r, open(sys.argv[1], "w"), indent = 1)
print("ADAM", r["same_as_the_test"], r["one_step_same"], r["routes"], "first step that differs", next((t for t, v in r["per_step"].items() if v), None), flush = True)
print(json.dumps(r["per_step"][1])[:600]); print(json.dumps(one)[:1800])
