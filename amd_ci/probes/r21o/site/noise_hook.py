"""Starting noise from files, so that two cards render the same clips. R21O_NOISE = folder: <seed>_<n>.pt there is used for the n-th draw of a clip
(the card still draws, its generator moves on as usual); R21O_OWN = folder: every own draw is written there once. Only torch.randn with a card generator seeded 1234 to 1241."""
import os, sys, threading, time
DEV = os.environ.get("R21O_DEV", "cuda")
IN, OWN = os.environ.get("R21O_NOISE"), os.environ.get("R21O_OWN")


def _wrap(t):
    real = t.randn; n = {}

    def randn(*a, **k):
        g = k.get("generator"); s = g.initial_seed() if g is not None and g.device.type == DEV else 0
        if not 1234 <= s <= 1241:
            return real(*a, **k)
        first = t.equal(g.get_state(), t.Generator(device = g.device).manual_seed(s).get_state()); x = real(*a, **k)
        n[s] = 0 if first else n.get(s, -1) + 1
        name = f"{s}_{n[s]}.pt"; what = f"seed {s} draw {n[s]} {tuple(x.shape)} {x.dtype}"
        if OWN and not os.path.exists(f"{OWN}/{name}"):
            os.makedirs(OWN, exist_ok = True); t.save(x.detach().cpu(), f"{OWN}/{name}.tmp"); os.replace(f"{OWN}/{name}.tmp", f"{OWN}/{name}")
        if not IN or not os.path.exists(f"{IN}/{name}"):
            print("NOISE own", what, flush = True); return x
        y = t.load(f"{IN}/{name}", map_location = "cpu", weights_only = True)
        if y.shape != x.shape or y.dtype != x.dtype:
            print("NOISE MISMATCH", what, tuple(y.shape), y.dtype, flush = True); return x
        print("NOISE file", what, "own differs" if not t.equal(y, x.cpu()) else "own is equal", flush = True)
        return y.to(x.device)

    t.randn = randn; print("NOISE hook on", IN, OWN, flush = True)


def _go():
    while True:
        t = sys.modules.get("torch")
        if t is not None and hasattr(t, "compile") and hasattr(t, "randn") and not getattr(t.__spec__, "_initializing", False):
            break
        time.sleep(0.2)
    try:
        _wrap(t)
    except Exception as e:
        print("NOISE hook failed", repr(e)[:200], flush = True)


if IN or OWN:
    threading.Thread(target = _go, name = "r21o-noise", daemon = True).start()
