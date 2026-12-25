"""Tensors that go GPU -> RAM -> GPU come back with wrong 4 KiB pages when the machine is short of memory.

AMD APU, Linux, PyTorch only. Run it several times; the fault does not show in every process:
    for i in $(seq 10); do python rocm_repro.py; done
    for i in $(seq 10); do GPU_PINNED_MIN_XFER_SIZE=4194304 python rocm_repro.py; done
It needs swap and really uses up the RAM (about 3 GB stay available). It gives up when less than 1 GB is left."""
import os, sys, threading, time
import torch

GB = 1 << 30
MODEL, POOL_LEFT, DECODE, RAM_LEFT = 12 * GB, 28 * GB, 16 * GB, 19 * GB


def available():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable"))


def guard():
    while True:
        if available() < GB:
            print("less than 1 GB of RAM left, stopping", flush=True)
            os._exit(3)
        time.sleep(0.05)


def weight(i, size):  # the same bytes again at any time
    return torch.randint(0, 256, (size,), dtype=torch.uint8, device="cuda", generator=torch.Generator("cuda").manual_seed(i))


def round_trip(model, decode):
    for i, tensor in enumerate(model):
        model[i] = tensor.to("cpu")
    del tensor
    torch.cuda.empty_cache()
    work = [torch.full((GB,), 3, dtype=torch.uint8, device="cuda") for _ in range(decode // GB)]
    torch.cuda.synchronize()
    time.sleep(1)
    del work
    torch.cuda.empty_cache()
    for i, tensor in enumerate(model):
        model[i] = tensor.to("cuda")
    del tensor
    torch.cuda.synchronize()
    wrong = []
    for i, tensor in enumerate(model):
        good = weight(i, tensor.numel())
        bad = (tensor != good).nonzero().view(-1)
        if bad.numel():
            wrong.append((i, tensor.numel(), bad.numel(), int(bad[0]), int(bad[-1])))
            model[i] = good
    return wrong


threading.Thread(target=guard, daemon=True).start()
free, total = torch.cuda.mem_get_info()
ballast = [torch.full((GB,), 7, dtype=torch.uint8, device="cuda") for _ in range(max(0, free - POOL_LEFT) // GB)]
sizes = [(37 << 20) + 512 * (i % 7) for i in range(320)] + [(4096 << (i % 9)) + 64 * (i % 5) for i in range(1200)]
model = [weight(i, size) for i, size in enumerate(sizes)]
print(torch.__version__, "HIP", torch.version.hip, torch.cuda.get_device_name(), "kernel", os.uname().release,
      "GPU_PINNED_MIN_XFER_SIZE", os.environ.get("GPU_PINNED_MIN_XFER_SIZE"), flush=True)
found = round_trip(model, 0)
print("enough memory:", len(found), "tensors wrong", flush=True)
other = torch.ones(max(0, available() - RAM_LEFT), dtype=torch.uint8)  # other programs


def use():
    while True:
        for start in range(0, other.numel(), 1 << 28):
            other[start : start + (1 << 28) : 4096] += 1
            time.sleep(0.02)


threading.Thread(target=use, daemon=True).start()
time.sleep(2)
found += round_trip(model, DECODE)
print("short of memory:", len(found), "tensors wrong in all")
for i, size, count, first, last in found[:8]:
    print(f"  tensor {i} of {size} bytes: {count} bytes wrong, from {first} to {last}")
print("WRONG" if found else "RIGHT", flush=True)
os._exit(1 if found else 0)
