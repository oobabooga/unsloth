"""How many files torch.compile leaves open on this card, and what happens at the limit. argv: OUT LIMIT COUNT ; the soft limit is LIMIT before unsloth is imported."""
import json, os, resource, sys
out, limit, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]; resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
import unsloth, torch
n = lambda: len(os.listdir("/proc/self/fd")); r = {"ok": True, "start": n(), "soft_after_import": resource.getrlimit(resource.RLIMIT_NOFILE), "shell": hard, "steps": []}; print("FILES at the start", r["start"], "limit now", r["soft_after_import"], flush = True); x = torch.randn(64, 64, device = "cuda")
for i in range(count):
    f = torch.compile(eval(f"lambda x: ((x + {i + 1}).sin() * {i + 2}).sum(0) - x.cos().mean(1)"))
    try: f(x)
    except Exception as e: r["failed_at"] = [i, type(e).__name__, str(e)[:300]]; print("FILES compile", i, "failed:", type(e).__name__, str(e).replace("\n", " ")[:200], flush = True); break
    if i % 20 == 19: r["steps"].append([i + 1, n()]); print("FILES after", i + 1, "compiled functions:", n(), flush = True)
json.dump(r, open(out, "w")); print("FILES done", r.get("failed_at"), flush = True)
