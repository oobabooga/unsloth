import os, sys, time, torch
print("state", os.environ.get("TESTQ_STATE"), torch.__version__, torch.cuda.get_device_name(0), flush = True)
if "head-fails" in sys.argv: assert os.environ["TESTQ_STATE"] != "head", "this one fails at the head on purpose"
if "unsloth" in sys.argv: import unsloth; print(unsloth.__file__)
x = torch.randn(512, 512, device = "cuda", dtype = torch.bfloat16); y = (x @ x).float(); assert torch.isfinite(y).all()
open(os.path.join(os.environ["TESTQ_OUT"], "r.txt"), "w").write("%.3f" % y.std().item()); print("OK")
