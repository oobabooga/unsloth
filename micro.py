"""Cold cost of tiling convolutions (kernel = stride) on ROCm, one process per arm with an empty MIOpen user cache.
python micro.py conv|immediate|matmul"""
import glob, json, os, sqlite3, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
arm = sys.argv[1]; D = "cuda"
if arm == "immediate": torch.backends.miopen.immediate = True
def kernels():
    n = 0
    for f in glob.glob(os.environ["MIOPEN_CUSTOM_CACHE_DIR"] + "/**/*", recursive=True) + glob.glob(os.environ["MIOPEN_USER_DB_PATH"] + "/**/*", recursive=True):
        if os.path.isfile(f):
            try:
                c = sqlite3.connect(f)
                for (t,) in c.execute("select name from sqlite_master where type='table'").fetchall(): n += c.execute(f"select count(*) from {t}").fetchone()[0]
            except Exception: pass
    return n
def tile(x, w, b, k):
    nd = len(k); n, c = x.shape[:2]; g = [s // q for s, q in zip(x.shape[2:], k)]
    x = x[(slice(None), slice(None)) + tuple(slice(0, a * q) for a, q in zip(g, k))]
    if all(a == 1 for a in g): return F.linear(x.reshape(n, -1), w.flatten(1), b).view(n, -1, *g)
    x = x.reshape(n, c, *[v for a, q in zip(g, k) for v in (a, q)])
    x = x.permute(0, *[2 + 2 * i for i in range(nd)], 1, *[3 + 2 * i for i in range(nd)]).flatten(1 + nd)
    return F.linear(x, w.flatten(1), b).movedim(-1, 1)
def run(name, conv, shape, grad=False):
    x = torch.randn(shape, device=D, dtype=conv.weight.dtype); conv.requires_grad_(grad); T = []; k0 = kernels()
    for i in range(3):
        torch.cuda.synchronize(); t = time.perf_counter()
        y = tile(x, conv.weight, conv.bias, conv.kernel_size) if arm == "matmul" else conv(x)
        if grad: y.float().square().sum().backward()
        torch.cuda.synchronize(); T.append(round(time.perf_counter() - t, 4))
    e = None
    if arm != "matmul":
        with torch.no_grad(): r = F.conv3d if len(conv.kernel_size) == 3 else F.conv2d; r = r(x.cpu().float(), conv.weight.cpu().float(), conv.bias.cpu().float(), conv.stride)
        e = float((y.detach().cpu().float() - r).abs().max() / r.abs().max())
    print("MICRO", json.dumps(dict(arm=arm, name=name, shape=list(shape), grad=grad, seconds=T, new_cache_rows=kernels() - k0, err=e)), flush=True)
torch.manual_seed(0); bf = torch.bfloat16
print("MICRO_SETUP", torch.__version__, torch.cuda.get_device_name(0), "miopen", torch.backends.miopen.is_available() if hasattr(torch.backends.miopen, "is_available") else None, flush=True)
q3 = nn.Conv3d(3, 1024, (2, 16, 16), (2, 16, 16)).to(D, bf)
for n in (256, 260, 1024, 2300): run("qwen3vl patch_embed", q3, (n, 3, 2, 16, 16))
run("qwen3vl patch_embed trained", q3, (1024, 3, 2, 16, 16), True)
run("qwen3vl patch_embed trained", q3, (1100, 3, 2, 16, 16), True)
px = nn.Conv2d(3, 1024, 14, 14).to(D, bf)
for s in ((1, 3, 448, 560), (1, 3, 560, 700), (4, 3, 560, 560)): run("pixtral / mllama / siglip patch_conv", px, s)
dn = nn.Conv2d(1024, 2048, 2, 2).to(D, bf)
for n in (256, 300): run("glm4v downsample", dn, (n, 1024, 2, 2))
lA = nn.Conv3d(3, 16, (2, 16, 16), (2, 16, 16)).to(D, torch.float32)
run("lora_A on the patch embedding", lA, (1024, 3, 2, 16, 16), True)
if "big" in sys.argv: run("qwen3vl patch_embed", q3, (16384, 3, 2, 16, 16))
print("MICRO_OK", arm, flush=True)
