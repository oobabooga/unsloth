# RAM and commit a load takes on this PC, for the plan of the laptop run (public package, public files)
import ctypes
class M(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tc", "ac", "tv", "av", "ax")]
def mem():
    m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ap >> 20, m.ac >> 20
for f, repo in (("Qwen3.5-4B-UD-Q4_K_XL.gguf", "Qwen3.5-4B-GGUF"), ("Qwen3.5-9B-UD-Q4_K_XL.gguf", "Qwen3.5-9B-GGUF"), ("gemma-4-12b-it-UD-Q4_K_XL.gguf", "gemma-4-12b-it-GGUF")):
    say(f, fetch("https://huggingface.co/unsloth/%s/resolve/main/%s" % (repo, f), os.path.join(W, f))[:16]); time.sleep(5)
    for rnd in (0, 1):
        a = mem(); low = [a[0], a[1]]; on = [1]
        def w():
            while on: m = mem(); low[0] = min(low[0], m[0]); low[1] = min(low[1], m[1]); time.sleep(0.1)
        t = threading.Thread(target=w); t.start(); arm("ram_" + f[:12], rnd, (7500,), None, m=f, write=False); on.clear(); t.join(); time.sleep(3); b = mem()
        say("RAM", f, "file MiB", os.path.getsize(os.path.join(W, f)) >> 20, "available before %d, lowest %d = %d MiB taken, after %d | commit before %d, lowest %d = %d MiB taken" % (a[0], low[0], a[0] - low[0], b[0], a[1], low[1], a[1] - low[1]))
