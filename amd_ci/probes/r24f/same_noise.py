"""python same_noise.py run.py ARGS: Studio, but every seeded starting noise comes from NumPy, so one seed gives the same picture noise on every card and computer
(PyTorch's CUDA generator spreads a draw over the card's units, so another card draws other numbers). Each draw is printed with its hash; two runs may only be compared if their hashes are equal."""
import hashlib, os, runpy, sys
SEED = int(os.environ.get("SAME_NOISE_SEED", "42")); COUNT = [0]


def numbers(shape, seed, nth):
    import numpy as np
    return np.random.Generator(np.random.PCG64([seed, nth])).standard_normal(tuple(shape)).astype("<f4")


def install():
    import torch
    real = torch.randn

    def fresh(g):
        return g.get_offset() == 0 if g.device.type == "cuda" else torch.equal(g.get_state(), torch.Generator().manual_seed(g.initial_seed()).get_state())

    def randn(*size, generator=None, **kw):
        g = generator[0] if isinstance(generator, (list, tuple)) and len(generator) == 1 else generator
        if not isinstance(g, torch.Generator) or g.initial_seed() != SEED: return real(*size, generator=generator, **kw) if generator is not None else real(*size, **kw)
        nth = COUNT[0] = 0 if fresh(g) else COUNT[0] + 1
        out = real(*size, generator=g, **kw)  # moves the generator on
        shape = tuple(out.shape); x = numbers(shape, SEED, nth)
        print("SAMENOISE", nth, shape, str(out.dtype)[6:], hashlib.sha256(x.tobytes()).hexdigest()[:16], flush=True)
        return torch.from_numpy(x).to(device=out.device, dtype=out.dtype)
    torch.randn = randn


if __name__ == "__main__":
    sys.path[0] = os.getcwd(); install(); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")
