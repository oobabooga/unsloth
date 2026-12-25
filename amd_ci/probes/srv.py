"""One Studio server (run.py as __main__), with a GC pause recorder and a small stats port."""
import gc, json, os, runpy, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

repo, port, stats_port, census_out = sys.argv[1], sys.argv[2], int(sys.argv[3]), (sys.argv[4] if len(sys.argv) > 4 else "")
pauses, t0 = [], [0.0]
freeze_info = {}


def cb(phase, info):
    if phase == "start":
        t0[0] = time.perf_counter()
    else:
        pauses.append((time.time(), info["generation"], (time.perf_counter() - t0[0]) * 1000, info["collected"]))


gc.callbacks.append(cb)
real_freeze = gc.freeze


def census():
    garbage = gc.collect()
    objs = gc.get_objects()
    seen, sizes, by_type = set(), [], {}
    def add(o):
        if id(o) in seen:
            return
        seen.add(id(o))
        try:
            s = sys.getsizeof(o)
            nb = getattr(o, "nbytes", 0) if type(o).__name__ in ("ndarray", "Tensor", "Parameter", "memoryview", "mmap") else 0
            s = max(s, int(nb))
        except Exception:
            return
        k = f"{type(o).__module__}.{type(o).__qualname__}"
        c = by_type.setdefault(k, [0, 0]); c[0] += 1; c[1] += s
        if s > 200_000:
            sizes.append((s, k, repr(o)[:90] if not isinstance(o, dict) else "dict keys " + repr(list(o)[:3])[:90]))
    for o in objs:
        add(o)
        for r in gc.get_referents(o):
            add(r)
    frames = sys._current_frames()
    return {
        "garbage_before_freeze": garbage, "gc_objects": len(objs), "all_objects": len(seen),
        "total_mb": round(sum(v[1] for v in by_type.values()) / 2**20, 1),
        "biggest": sorted(sizes, reverse=True)[:12],
        "top_types_mb": [(k, v[0], round(v[1] / 2**20, 1)) for k, v in sorted(by_type.items(), key=lambda x: -x[1][1])[:10]],
        "modules": {m: m in sys.modules for m in ("torch", "mlx", "numpy", "transformers", "diffusers", "unsloth", "IPython", "sentence_transformers", "pandas")},
        "threads": {t.name: (f"{frames[t.ident].f_code.co_filename.rsplit('/', 1)[-1]}:{frames[t.ident].f_code.co_name}" if t.ident in frames else "?") for t in threading.enumerate()},
    }


def freeze():
    if census_out:
        freeze_info.update(census())
    a = time.perf_counter()
    real_freeze()
    freeze_info.update(ms=(time.perf_counter() - a) * 1000, count=gc.get_freeze_count(), torch="torch" in sys.modules)
    if census_out:
        json.dump(freeze_info, open(census_out, "w"), indent=1)


gc.freeze = freeze


def stats(live):
    import psutil
    p = psutil.Process()
    out = {"rss_mb": round(p.memory_info().rss / 2**20, 1), "threads": p.num_threads(), "freeze": gc.get_freeze_count(), "freeze_info": freeze_info,
           "gc": gc.get_stats(), "n_pauses": len(pauses), "torch": "torch" in sys.modules}
    try:
        out["uss_mb"] = round(p.memory_full_info().uss / 2**20, 1)
    except Exception:
        pass
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available() and torch.cuda.is_initialized():
        out["cuda_alloc_mb"] = round(torch.cuda.memory_allocated() / 2**20, 2)
        out["cuda_reserved_mb"] = round(torch.cuda.memory_reserved() / 2**20, 2)
    if live:
        a = time.perf_counter(); out["collected"] = gc.collect(); out["collect_ms"] = round((time.perf_counter() - a) * 1000, 1)
        objs = gc.get_objects(); out["unfrozen_objects"] = len(objs)
        if torch is not None and hasattr(torch, "nn"):
            mods = [o for o in objs if issubclass(type(o), torch.nn.Module)]
            ps = {id(t): t for m in mods for t in list(m._parameters.values()) + list(m._buffers.values()) if t is not None}
            out["live_modules"], out["live_weights_mb"] = len(mods), round(sum(t.numel() * t.element_size() for t in ps.values()) / 2**20, 2)
        del objs
    return out


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        path, _, q = self.path.partition("?")
        body = json.dumps(pauses[int(q or 0):] if path == "/pauses" else stats(q == "live")).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", stats_port), H).serve_forever, daemon=True, name="soak-stats").start()
backend = os.path.join(repo, "studio", "backend")
sys.path[:0] = [backend, repo]
os.chdir(backend)
sys.argv = ["run.py", "--host", "127.0.0.1", "--port", port, "--api-only", "--no-cloudflare"]
runpy.run_path(os.path.join(backend, "run.py"), run_name="__main__")
