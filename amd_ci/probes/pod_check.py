#!/usr/bin/env python3
"""Does this GPU compute the same thing twice? About 2 minutes. Run it on a new machine before any other job, inside its lock.

  python pod_check.py [OUT.json] [--seconds 40]

Needs PyTorch; with unsloth_zoo installed it also runs the test that found an R9700 machine returning wrong gradients (one round in
five wrong there with the short pause between rounds; without the pause one in 65, and none of 800 on a Radeon 8060S). Exit code 0 = every round equal, 1 = wrong results: do not use this machine, 2 = that main test could not run, no verdict.
The cause there (card, VBIOS or driver) is open. A clean result covers this load only: that machine passed plain matmuls and inference without one error."""
import collections, glob, json, os, sys, time
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")   # unsloth_zoo imports without unsloth
import torch
A = [x for x in sys.argv[1:] if not x.startswith("--")]; out = A[0] if A and not A[0].isdigit() else None
S = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else 40.0; CPU = "--cpu" in sys.argv   # --cpu: dry run
if not CPU and not torch.cuda.is_available(): print("POD_CHECK no GPU in PyTorch"); sys.exit(2)
dev = "cpu" if CPU else "cuda"; V, R = (1000, 90) if CPU else (151936, 1484); sync = (lambda: None) if CPU else torch.cuda.synchronize; g = torch.Generator(dev).manual_seed(1); rn = lambda *s: torch.randn(*s, device = dev, generator = g)


def read(p):
    try: return open(p, errors = "replace").read().strip()
    except OSError: return None


facts = {"torch": torch.__version__, "hip": torch.version.hip, "gpu": "cpu" if CPU else str(torch.cuda.get_device_properties(0)), "kernel": os.uname().release if hasattr(os, "uname") else sys.platform, "amdgpu": read("/sys/module/amdgpu/version") or "in-tree", "cards": {}}
for c in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
    if read(c + "/vendor") == "0x1002":
        facts["cards"][os.path.basename(os.path.realpath(c))] = {"vbios": read(c + "/vbios_version"), "link": [read(c + "/current_link_speed"), read(c + "/current_link_width")], "vram": read(c + "/mem_info_vram_total"), "firmware": {os.path.basename(p): read(p) for p in sorted(glob.glob(c + "/fw_version/*"))}}
W = (rn(V, 1024) * 0.02).to(torch.bfloat16); H = rn(1, R, 1024).to(torch.bfloat16); L = torch.randint(0, V, (1, R), device = dev, generator = g); G = (rn(R, V) * 1e-4).to(torch.bfloat16); T = torch.arange(V, device = dev) == L.view(-1, 1)
try:
    from unsloth_zoo.fused_losses import unsloth_fused_ce_loss as fused
except Exception as e: fused, why = None, repr(e)[:200]


def main():   # the case that failed: Unsloth's loss and its gradient
    h = H.clone().requires_grad_(True); l = fused(None, h, W, None, L); l.backward(); return [l.detach(), h.grad]


def torch_steps():   # the same loss written with PyTorch only
    h = H[0].clone().requires_grad_(True); z = torch.nn.functional.linear(h, W).float(); z = z - z.detach().amax(-1, keepdim = True); a = torch.where(T, z, 0.0).sum(-1); b = torch.logsumexp(torch.where(T, torch.finfo(z.dtype).min, z), -1)
    l = torch.log1p(torch.exp(b - a)).sum() / R; l.backward(); return [l.detach(), h.grad]


def matmuls(): return [(H[0] @ W.T)[:, ::64].clone(), G @ W]


res = {"facts": facts, "tests": {}}; print("POD_CHECK", json.dumps(facts), flush = True)
for name, f, pause in (("unsloth_loss_after_idle", main if fused else None, 0.005), ("unsloth_loss", main if fused else None, 0), ("torch_steps_after_idle", torch_steps, 0.005), ("matmuls_after_idle", matmuls, 0.005)):
    if f is None: res["tests"][name] = {"not_run": why}; print("POD_CHECK", name, "NOT RUN:", why, flush = True); continue
    first = [f() for _ in range(7)]; same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a, b)); votes = [sum(same(a, b) for b in first) for a in first]; ref = first[votes.index(max(votes))]
    r = collections.Counter(); t = time.time(); budget = S if name.endswith("idle") else S / 2; r["wrong"] = 7 - max(votes); r["rounds"] = 7; del first
    while time.time() - t < budget:
        if pause: sync(); time.sleep(pause)
        r["wrong"] += not same(f(), ref); r["rounds"] += 1
    res["tests"][name] = dict(r); print("POD_CHECK", name, r["wrong"], "wrong of", r["rounds"], flush = True)
wrong = sum(x.get("wrong", 0) for x in res["tests"].values()); code = 1 if wrong else 2 if not fused else 0
res["verdict"] = {0: "CLEAN", 1: "WRONG RESULTS: do not use this machine", 2: "NO VERDICT: the main test did not run (unsloth_zoo missing)"}[code]; print("POD_CHECK", res["verdict"], flush = True)
if out: json.dump(res, open(out, "w"), indent = 1)
sys.exit(code)
