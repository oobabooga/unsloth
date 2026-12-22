# GQA (shared K / V heads) against repeated heads in torch's CPU attention, forward + backward.
import os, time, torch, torch.nn.functional as F
def med(f, n=7):
    f(); f(); t = []
    for _ in range(n): s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return 1e3 * sorted(t)[n // 2]
P = torch.get_num_threads()
for thr in sorted({4, 8, P}):
    if thr > P: continue
    torch.set_num_threads(thr)
    for name, H, KV, D in (("gemma3-1b", 4, 1, 256), ("qwen2.5-0.5b", 14, 2, 64), ("qwen2.5-1.5b", 12, 2, 128), ("smollm2-135m", 9, 3, 64), ("smollm2-360m", 15, 5, 64), ("llama3.2-1b", 32, 8, 64), ("qwen3-0.6b", 16, 8, 128), ("qwen3-4b", 32, 8, 128)):
        for B in (1, 2, 4, 8):
            for L in (128, 512, 1024):
                for dt in (torch.bfloat16, torch.float32):
                    if L == 1024 and (B > 2 or dt == torch.float32): continue
                    q, k, v = (torch.randn(B, h, L, D, dtype=dt).requires_grad_() for h in (H, KV, KV)); g = torch.randn(B, H, L, D, dtype=dt); r = {}
                    def f(gqa, back):
                        K, V = (k, v) if gqa else (x[:, :, None].expand(B, KV, H // KV, L, D).reshape(B, H, L, D) for x in (k, v))
                        o = F.scaled_dot_product_attention(q, K, V, None, is_causal=True, enable_gqa=gqa)
                        if back: torch.autograd.grad(o, (q, k, v), g)
                    a, b = med(lambda: f(True, True)), med(lambda: f(False, True))
                    print(f"M3 thr={thr} {name} B={B} L={L} {str(dt)[6:]} tasks={B*KV}: gqa {a:.2f} repeat {b:.2f} ratio {a/b:.2f} {'RULE' if B*KV < thr else ''}", flush=True)
