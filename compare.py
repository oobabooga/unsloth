"""compare.py DIR A B : every clip of run A against run B, same file names"""
import sys, pathlib, wave, numpy as np
d, a, b = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def rd(p): w = wave.open(str(p)); return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
for p in sorted(d.glob(a + ".*.wav")):
    q = d / p.name.replace(a + ".", b + ".", 1)
    if not q.exists(): print("COMPARE", a, b, p.name, "missing on one side"); continue
    x, y = rd(p), rd(q); n = min(len(x), len(y)); e = y[:n] - x[:n]
    print("COMPARE", a, b, p.name.split(".", 1)[1], "samples", len(x), len(y), "identical" if len(x) == len(y) and not e.any() else "SNR %.1f dB, largest difference %.5f of 1, samples equal %.2f %%" % (10 * np.log10((x[:n] ** 2).sum() / max((e ** 2).sum(), 1e-20)), abs(e).max(), 100 * (e == 0).mean()), flush=True)
    if len(x) == len(y) and e.any():
        m = 5 * wave.open(str(p)).getframerate() * wave.open(str(p)).getnchannels(); print("   each 5 s, dB:", " ".join("same" if not e[i:i + m].any() else "%.0f" % (10 * np.log10((x[i:i + m] ** 2).sum() / max((e[i:i + m] ** 2).sum(), 1e-20))) for i in range(0, n, m)), flush=True)
