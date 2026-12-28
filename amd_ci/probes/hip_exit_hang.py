"""Windows + ROCm: a Python process that streamed a model's layers to the GPU sometimes never exits.

pip install diffusers          (torch and torchvision from the ROCm for Windows index)
python hip_exit_hang.py [--starts 20] [--no-torchvision]

Each start is a new process: a small random model runs with diffusers' group offloading on a side stream, then the
script ends normally. A start that is still alive 25 s after its last line counts as hung and is killed.
"""
import argparse, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("--starts", type=int, default=20)
p.add_argument("--no-torchvision", action="store_true")
p.add_argument("--child", action="store_true")
a = p.parse_args()

if a.child:
    if a.no_torchvision:
        sys.modules["torchvision"] = None  # diffusers then runs without it
    import torch
    from diffusers.hooks import apply_group_offloading

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 1024)) for _ in range(12)]
            )

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    gpu = torch.device("cuda")
    net = Net()
    apply_group_offloading(
        net, onload_device=gpu, offload_device=torch.device("cpu"), offload_type="block_level",
        num_blocks_per_group=1, use_stream=True, record_stream=True,
    )
    with torch.inference_mode():
        for _ in range(8):
            net(torch.randn(8, 1024, device=gpu)).sum().item()
    print("done", "torchvision" if sys.modules.get("torchvision") else "no torchvision", flush=True)
    sys.exit(0)

import torch
print("torch", torch.__version__, "HIP", torch.version.hip, torch.cuda.get_device_name(0), flush=True)
hung = 0
for n in range(a.starts):
    cmd = [sys.executable, __file__, "--child"] + (["--no-torchvision"] if a.no_torchvision else [])
    q = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    for line in q.stdout:
        if line.startswith("done"):
            break
    t = time.time()
    try:
        rc = q.wait(25)
        print(f"start {n}: {line.strip()}, exit code {rc} after {time.time() - t:.1f} s", flush=True)
    except subprocess.TimeoutExpired:
        hung += 1
        print(f"start {n}: {line.strip()}, HUNG", flush=True)
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(q.pid)], capture_output=True)
print(f"{hung} of {a.starts} hung")
