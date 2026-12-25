#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vkbench.py KIND GIB [MAX_S] : how fast an integrated GPU's Vulkan memory takes model weights, without llama.cpp. Standard library only.
KIND host = device-local memory that the CPU can write (what llama.cpp takes on an integrated GPU), written with memcpy;
KIND staged = device-local memory without CPU access, written through a 64 MiB staging buffer and vkCmdCopyBuffer; KIND types = only list the memory types.
GIB is allocated in blocks of 1 GiB first (as llama.cpp does), then filled with random bytes block by block, then every block is read once by the GPU (1 MiB each). Prints JSON lines."""
import ctypes as C, json, os, sys, time
import winmem as M
u32, u64, P = C.c_uint32, C.c_uint64, C.c_void_p; NT = os.name == "nt"; vk = C.CDLL("vulkan-1.dll" if NT else "libvulkan.so.1"); T0 = time.time()


def st(*f): return type("S", (C.Structure,), {"_fields_": [("s%d" % i, x) for i, x in enumerate(f)]})


def call(n, *a):
    f = getattr(vk, n); f.restype = C.c_int32; r = f(*a)
    if r: raise RuntimeError("%s returned %d" % (n, r))


def say(**k): print(json.dumps(dict(t=round(time.time() - T0, 1), **k, **{x: round(y, 1) for x, y in M.pc().items()})), flush=True)


App, Inst = st(u32, P, C.c_char_p, u32, C.c_char_p, u32, u32), st(u32, P, u32, P, u32, P, u32, P)
QC, Dev = st(u32, P, u32, u32, u32, P), st(u32, P, u32, u32, P, u32, P, u32, P, P); Alloc, Buf, Req = st(u32, P, u64, u32), st(u32, P, u32, u64, u32, u32, u32, P), st(u64, u64, u32)
PoolC, CbA, CbB, Sub, Cpy = st(u32, P, u32, u32), st(u32, P, P, u32, u32), st(u32, P, u32, P), st(u32, P, u32, P, P, u32, P, u32, P), st(u64, u64, u64)
Types = st(u32, (u32 * 2) * 32, u32, st(u64, u32) * 16); R = C.byref
kind = sys.argv[1]; G = float(sys.argv[2]) if len(sys.argv) > 2 else 0; LIM = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
a = App(0, None, b"bench", 1, b"bench", 1, (1 << 22) | (1 << 12)); i = Inst(1, None, 0, C.cast(C.pointer(a), P), 0, None, 0, None); inst = P(); call("vkCreateInstance", R(i), None, R(inst))
n = u32(8); D = (P * 8)(); call("vkEnumeratePhysicalDevices", inst, R(n), D); best = None
for k in range(n.value):
    b = C.create_string_buffer(4096); vk.vkGetPhysicalDeviceProperties(P(D[k]), b); ty = C.cast(b, C.POINTER(u32))[4]; nm = b.raw[20:276].split(b"\0")[0].decode(errors="replace")
    if best is None or {1: 0, 2: 1}.get(ty, 5) < {1: 0, 2: 1}.get(best[1], 5): best = (P(D[k]), ty, nm)
pd, ty, nm = best; m = Types(); vk.vkGetPhysicalDeviceMemoryProperties(pd, R(m)); F = [(1, "device-local"), (2, "host-visible"), (4, "coherent"), (8, "cached"), (64, "AMD-coherent"), (128, "AMD-uncached")]
if kind == "types":
    say(device=nm, integrated=ty == 1, heaps=["%d: %.1f GiB%s" % (j, m.s3[j].s0 / 2**30, " device-local" if m.s3[j].s1 & 1 else "") for j in range(m.s2)], types=["%d: heap %d %s" % (j, m.s1[j][1], "+".join(y for x, y in F if m.s1[j][0] & x) or "none") for j in range(m.s0)]); sys.exit()
pr = C.c_float(1); q = QC(2, None, 0, 0, 1, C.cast(C.pointer(pr), P)); d = Dev(3, None, 0, 1, C.cast(C.pointer(q), P), 0, None, 0, None, None); dev = P(); call("vkCreateDevice", pd, R(d), None, R(dev)); que = P(); vk.vkGetDeviceQueue(dev, 0, 0, R(que))


def buffer(size, want, deny):
    b = u64(); c = Buf(12, None, 0, size, 0x23, 0, 0, None); call("vkCreateBuffer", dev, R(c), None, R(b)); r = Req(); vk.vkGetBufferMemoryRequirements(dev, b, R(r))
    j = next((j for j in range(m.s0) if r.s2 >> j & 1 and m.s1[j][0] & want == want and not m.s1[j][0] & deny), None)
    if j is None: raise RuntimeError("no memory type with %d and without %d" % (want, deny))
    x = u64(); call("vkAllocateMemory", dev, R(Alloc(5, None, r.s0, j)), None, R(x)); call("vkBindBufferMemory", dev, b, x, u64(0)); p = P()
    if want & 2: call("vkMapMemory", dev, x, u64(0), u64(2**64 - 1), 0, R(p))
    return b, p.value, j


pool, cb = u64(), P(); call("vkCreateCommandPool", dev, R(PoolC(39, None, 2, 0)), None, R(pool)); call("vkAllocateCommandBuffers", dev, R(CbA(40, None, pool.value, 0, 1)), R(cb))


def copy(src, dst, regions):
    call("vkBeginCommandBuffer", cb, R(CbB(42, None, 1, None))); r = (Cpy * len(regions))(*[Cpy(*x) for x in regions]); vk.vkCmdCopyBuffer(cb, src, dst, len(regions), r); call("vkEndCommandBuffer", cb)
    call("vkQueueSubmit", que, 1, R(Sub(4, None, 0, None, None, 1, C.cast(C.pointer(cb), P), 0, None)), u64(0)); call("vkQueueWaitIdle", que)


N = 64 << 20; B = 1 << 30 if G >= 1 else 128 << 20; src = os.urandom(N); L = []; t = time.time(); smp = M.Sampler(); say(step="start", kind=kind, device=nm)
s, sp, _ = buffer(N, 6, 0); back, _, _ = buffer(N, 6, 0)
for k in range(int(G * 2**30 // B)): L.append(buffer(B, *((7, 0) if kind == "host" else (1, int(os.environ.get("BENCH_DENY", 2))))))
say(step="allocated", gib=len(L) * B / 2**30, seconds=round(time.time() - t, 1), type=L[0][2]); t = time.time(); done = 0
for k, (b, p, _) in enumerate(L):
    z = time.time()
    for o in range(0, B, N):
        if kind == "host": C.memmove(p + o, src, N)
        else: C.memmove(sp, src, N); copy(s, b, [(0, o, N)])
    done += 1; say(step="block %d" % k, gib_per_s=round(B / 2**30 / max(1e-6, time.time() - z), 2), **{x: round(y, 1) for x, y in M.proc(None).items() if x in ("ws", "priv")})
    if time.time() - t > LIM: say(step="time limit"); break
say(step="written", gib=done * B / 2**30, seconds=round(time.time() - t, 1)); t = time.time()
for b, _, _ in L[:done]: copy(b, back, [(0, 0, 1 << 20)])
say(step="GPU read of 1 MiB in every block", seconds=round(time.time() - t, 2)); t = time.time()
for b, _, _ in L[:done]: copy(b, back, [(o, 0, N) for o in range(0, B, N)])
say(step="GPU read of everything", seconds=round(time.time() - t, 2), gib_per_s=round(done * B / 2**30 / max(1e-6, time.time() - t), 1)); json.dump(smp.stop(), open(os.environ.get("BENCH_OUT", "bench.json"), "w"))
os._exit(0)
