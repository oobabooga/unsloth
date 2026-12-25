"""Wrong data after a copy from or to ordinary memory whose pages changed since the last copy. PyTorch only, no memory shortage needed.
A 4 MiB buffer is copied to the GPU; the program gives some of its pages back to the kernel (madvise) and writes new data; the buffer is copied again. The second copy must hold the new data."""
import argparse, json, mmap, os, random, time
import torch
p = argparse.ArgumentParser(); p.add_argument("--seconds", type = float, default = 20); p.add_argument("--out"); a = p.parse_args(); DRY = os.environ.get("R22S_DRY"); DEV = "cpu" if DRY else "cuda"
SIZE, N, PAGE = 4 << 20, 32, 4096; rnd = random.Random(3); g = torch.Generator().manual_seed(1); torch.set_num_threads(4)
trusted = torch.empty(SIZE, dtype = torch.uint8, pin_memory = not DRY)   # the comparison never uses the path under test
def to_gpu(x): trusted.copy_(x); return trusted.to(DEV, copy = True)
def to_ram(x): trusted.copy_(x); return trusted.clone()
def new(): return torch.randint(0, 256, (SIZE,), dtype = torch.uint8, generator = g)
R = []
for pages in ("4k", "huge"):
    for how in ("none", "dontneed", "pageout"):
        M = [mmap.mmap(-1, SIZE + (2 << 20)) for _ in range(N)]
        for m in M: m.madvise(mmap.MADV_HUGEPAGE if pages == "huge" else mmap.MADV_NOHUGEPAGE)
        B = []
        for m in M:
            t = torch.frombuffer(m, dtype = torch.uint8); o = -t.data_ptr() % (2 << 20); B.append((m, o, t[o:o + SIZE]))
        x = {"pages": pages, "how": how, "up": 0, "up_wrong": 0, "down": 0, "down_wrong": 0, "examples": []}; t0 = time.time()
        def holes(m, o):
            H = []
            for _ in range(rnd.randint(1, 6)):
                k = rnd.randrange(0, SIZE // PAGE - 64); n = rnd.randint(1, 64); H.append([k, n])
                if how == "dontneed": m.madvise(mmap.MADV_DONTNEED, o + k * PAGE, n * PAGE)
                if how == "pageout": m.madvise(21, o + k * PAGE, n * PAGE)   # MADV_PAGEOUT: what the kernel does when memory is short
            return H
        def note(way, H, bad, got, old, want):
            q = torch.unique(bad.nonzero().view(-1) // PAGE); x[way + "_wrong"] += 1
            if len(x["examples"]) < 6: x["examples"].append({"way": way, "wrong_pages": int(q.numel()), "first_pages": q[:12].tolist(), "given_back": H, "bytes": int(bad.sum()), "is_old_data": round(float((got == old)[bad].float().mean()), 3)})
        while time.time() - t0 < a.seconds:
            for m, o, b in B:
                old = new(); b.copy_(old); b.to(DEV, copy = True); H = holes(m, o); want = new(); b.copy_(want); c = b.to(DEV, copy = True); x["up"] += 1
                w = to_gpu(want); bad = c != w
                if bad.any(): note("up", H, bad.cpu(), to_ram(c), old, want)
                src = to_gpu(old); H = holes(m, o); b[::PAGE] = 7; b.copy_(src); x["down"] += 1; bad = b != old
                if bad.any(): note("down", H, bad, b.clone(), want, old)
        R.append(x); print(json.dumps(x)[:1500], flush = True)
        if a.out: open(a.out, "w").write(json.dumps(R))
        del B, b
