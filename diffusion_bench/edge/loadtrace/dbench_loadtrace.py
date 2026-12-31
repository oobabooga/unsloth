"""R9h cold-load tracer (diagnostic only, never shipped). Enabled by DBENCH_LOADTRACE=1 in the Studio server env.
Wraps the load steps between diffusion.prompt_cache.install and install_cfg_batch with wall-clock timers, and
samples the loading thread's stack every DBENCH_LOADTRACE_MS (default 100) ms inside that window. Lines go to stderr
(the server log) prefixed LOADTRACE. DBENCH_CKPRELOAD=1 also runs one tiny conv2d on a background thread when the
window opens (MIOpen handle + CK grouped-conv library load off the request path)."""
import functools
import os
import sys
import threading
import time
import traceback

_T0 = time.time()
_state = {"tid": None, "open": False, "wrapped": set(), "ck": False}
_SAMPLE_S = float(os.environ.get("DBENCH_LOADTRACE_MS", "100")) / 1000.0


def _emit(msg):
    try:
        sys.stderr.write("LOADTRACE %s %.3f %s\n" % (time.strftime("%H:%M:%S", time.localtime()) + ("%.3f" % (time.time() % 1))[1:],
                                                     time.perf_counter(), msg))
        sys.stderr.flush()
    except Exception:
        pass


def _ckpreload():
    try:
        import torch
        t0 = time.perf_counter()
        x = torch.randn(1, 16, 64, 64, device = "cuda", dtype = torch.bfloat16)
        w = torch.randn(128, 16, 3, 3, device = "cuda", dtype = torch.bfloat16)
        torch.nn.functional.conv2d(x, w, padding = 1)
        torch.cuda.synchronize()
        _emit("ckpreload done %.3f s" % (time.perf_counter() - t0))
    except Exception as exc:
        _emit("ckpreload failed %r" % (exc,))



def _copydiag(pipe):
    """DBENCH_COPYDIAG=1 (diagnostic arm, main thread, before the placement): host->device copy bandwidth of a
    touched 1 GiB pageable tensor, the same from pinned memory, a 64 MiB pinned-staging chunked copy, then one
    read per 4 KiB page over every CPU weight of the pipeline (the mmap fault cost), each timed."""
    import torch
    G = 1 << 30
    def bw(name, fn, nbytes):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        _emit("copydiag %s %.3f s %.2f GB/s" % (name, dt, nbytes / dt / 1e9))
    try:
        x = torch.ones(G, dtype = torch.uint8)
        for i in range(2):
            bw("pageable_1GiB_%d" % i, lambda: x.to("cuda"), G)
        xp = x.pin_memory()
        bw("pinned_1GiB", lambda: xp.to("cuda", non_blocking = True), G)
        stage = [torch.empty(64 << 20, dtype = torch.uint8).pin_memory() for _ in range(2)]
        dst = torch.empty(G, dtype = torch.uint8, device = "cuda")
        def staged():
            ev = [None, None]
            for k, off in enumerate(range(0, G, 64 << 20)):
                b = k % 2
                if ev[b] is not None:
                    ev[b].synchronize()
                stage[b].copy_(x[off:off + (64 << 20)])
                dst[off:off + (64 << 20)].copy_(stage[b], non_blocking = True)
                ev[b] = torch.cuda.Event(); ev[b].record()
        bw("staged64M_1GiB", staged, G)
        del x, xp, stage, dst
        seen = set(); nb = 0; ntens = 0
        t0 = time.perf_counter()
        for comp in (getattr(pipe, "components", {}) or {}).values():
            if not isinstance(comp, torch.nn.Module):
                continue
            for tt in list(comp.parameters()) + list(comp.buffers()):
                if tt.device.type != "cpu" or not tt.is_contiguous() or tt.numel() == 0:
                    continue
                key = tt.data_ptr()
                if key in seen:
                    continue
                seen.add(key)
                flat = tt.detach().reshape(-1).view(torch.uint8)
                flat[::4096].sum()
                nb += flat.numel(); ntens += 1
        dt = time.perf_counter() - t0
        _emit("copydiag prefault %d tensors %.2f GB %.3f s" % (ntens, nb / 1e9, dt))
    except Exception as exc:  # noqa: BLE001
        _emit("copydiag failed %r" % (exc,))



def _cpu_weights(pipe):
    import torch
    seen = set(); out = []
    for comp in (getattr(pipe, "components", {}) or {}).values():
        if not isinstance(comp, torch.nn.Module):
            continue
        for tt in list(comp.parameters()) + list(comp.buffers()):
            if tt.device.type != "cpu" or not tt.is_contiguous() or tt.numel() == 0 or tt.data_ptr() in seen:
                continue
            seen.add(tt.data_ptr()); out.append(tt.detach().reshape(-1).view(torch.uint8))
    return out


def _prefault(flats, threads):
    """One read per 4 KiB page of every tensor, `threads` workers pulling tensors in placement order."""
    lock = threading.Lock(); it = iter(flats); done = [0]
    def work():
        while True:
            with lock:
                f = next(it, None)
            if f is None:
                return
            f[::4096].sum(); done[0] += f.numel()
    ts = [threading.Thread(target = work, daemon = True) for _ in range(threads)]
    for x in ts: x.start()
    return ts, done


def _pfmode(pipe, mode):
    """DBENCH_PF=bg1|bg4 (prefault on background threads, overlapping the placement) | sync4 (4-thread prefault,
    then one device allocation of the total, both timed on the load thread, then the placement)."""
    import torch
    flats = _cpu_weights(pipe); nb = sum(f.numel() for f in flats)
    if mode.startswith("bg"):
        t0 = time.perf_counter(); ts, done = _prefault(flats, int(mode[2:]))
        def join():
            for x in ts: x.join()
            _emit("pf %s done %d tensors %.2f GB %.3f s (background)" % (mode, len(flats), nb / 1e9, time.perf_counter() - t0))
        threading.Thread(target = join, daemon = True).start()
        return
    t0 = time.perf_counter(); ts, done = _prefault(flats, 4)
    for x in ts: x.join()
    _emit("pf sync4 %d tensors %.2f GB %.3f s" % (len(flats), nb / 1e9, time.perf_counter() - t0))
    t0 = time.perf_counter(); torch.cuda.synchronize()
    blk = torch.empty(nb + (256 << 20), dtype = torch.uint8, device = "cuda"); torch.cuda.synchronize()
    _emit("pf alloc %.2f GB %.3f s" % (blk.numel() / 1e9, time.perf_counter() - t0))
    del blk


def _wrap(owner, name, label):
    fn = getattr(owner, name, None)
    if fn is None or getattr(fn, "_dbench_lt", False) or not callable(fn):
        return False

    @functools.wraps(fn)
    def w(*a, **k):
        if label == "apply_memory_plan" and os.environ.get("DBENCH_FASTUP") == "1":
            # diagnostic: let Studio's pinned-ring fast_upload run on this integrated GPU for the placement only
            hp = sys.modules.get("core.inference.host_pinning")
            if hp is not None:
                orig = hp.host_pinning_allowed
                hp.host_pinning_allowed = lambda device = None: True
                try:
                    t0 = time.perf_counter()
                    try:
                        return fn(*a, **k)
                    finally:
                        _emit("step %s %.3f s (fastup)" % (label, time.perf_counter() - t0))
                finally:
                    hp.host_pinning_allowed = orig
        t0 = time.perf_counter()
        is_open = label == "prompt_cache.install"
        if label in ("install_cfg_batch",):
            _state["open"] = False
        try:
            return fn(*a, **k)
        finally:
            dt = time.perf_counter() - t0
            if dt >= 0.005 or is_open or label == "install_cfg_batch":
                _emit("step %s %.3f s" % (label, dt))
            if is_open and _state["tid"] is None and os.environ.get("DBENCH_COPYDIAG") == "1" and a:
                _copydiag(a[0])
            if is_open and _state["tid"] is None and os.environ.get("DBENCH_PF") and a:
                try:
                    _pfmode(a[0], os.environ["DBENCH_PF"])
                except Exception as exc:  # noqa: BLE001
                    _emit("pf failed %r" % (exc,))
            if is_open and _state["tid"] is None:
                _state["tid"] = threading.get_ident()
                _state["open"] = True
                _emit("window open")
                if os.environ.get("DBENCH_CKPRELOAD") == "1" and not _state["ck"]:
                    _state["ck"] = True
                    threading.Thread(target = _ckpreload, daemon = True, name = "dbench-ckpre").start()
            if label == "install_cfg_batch" and _state["tid"] is not None:
                _emit("window close")
                _state["tid"] = None

    w._dbench_lt = True
    setattr(owner, name, w)
    return True


DIFF_NAMES = ["refine_plan_for_multigpu", "request_background_encoder_pins", "apply_memory_plan",
              "_drop_tp2_compile_marks", "start_background_pins", "applied_plan",
              "_drop_measured_reserve_for_layer_split", "install_encode_release", "_engage_streamed_expandable",
              "_pin_baked_lora_scales", "denoisers_pinned_resident", "engage_pinned_denoisers",
              "compile_pipe_below_offload_hooks", "arm_graphs_after_placement", "build_resolved_record",
              "int8_annotate_resolved", "annotate_attention_resolved", "install_cfg_parallel", "install_cfg_batch",
              "set_cfg_parallel_fallback", "_denoiser_hooked", "attention_resolved_entry", "int8_resolved_entry",
              "native_quant_reason", "_dense_fast_path_reason"]
SUB = {"core.inference.rocm_shared_mapping": ["share_pipeline_mapped_weights"],
       "core.inference.diffusion_tp2": ["engage_for_plan", "place_atomically"],
       "core.inference.diffusion_ref_preprocess": ["warm"],
       "core.inference.diffusion_prompt_cache": ["install"],
       "core.inference.diffusion_cuda_graph": ["arm_block_graphs"],
       "core.inference.diffusion_autoopt": ["record_load_steps", "finalize"],
       "core.inference.diffusion_bg_compile": ["arm", "load_time_enabled"]}


def _patch_round():
    mods = sys.modules
    d = mods.get("core.inference.diffusion")
    if d is not None and hasattr(d, "install_cfg_batch"):
        for n in DIFF_NAMES:
            if (d.__name__, n) not in _state["wrapped"] and _wrap(d, n, n):
                _state["wrapped"].add((d.__name__, n))
        for v in list(vars(d).values()):
            if isinstance(v, type) and "_small_host_plan" in vars(v) and (v.__name__, "_small_host_plan") not in _state["wrapped"]:
                if _wrap(v, "_small_host_plan", "_small_host_plan"):
                    _state["wrapped"].add((v.__name__, "_small_host_plan"))
    for mn, names in SUB.items():
        m = mods.get(mn)
        if m is None:
            continue
        for n in names:
            label = ("prompt_cache.install" if n == "install" else mn.rsplit(".", 1)[1] + "." + n)
            if (mn, n) not in _state["wrapped"] and _wrap(m, n, label):
                _state["wrapped"].add((mn, n))


def _fmt(frame):
    out = []
    for fs in traceback.extract_stack(frame)[-24:]:
        f = fs.filename.replace("\\", "/")
        short = "/".join(f.split("/")[-2:])
        out.append("%s:%s:%d" % (short, fs.name, fs.lineno))
    return " < ".join(reversed(out))


def _loop():
    announced = False
    while True:
        try:
            _patch_round()
            if not announced and ("core.inference.diffusion", "install_cfg_batch") in _state["wrapped"]:
                announced = True
                _emit("wrapped %d" % len(_state["wrapped"]))
            tid = _state["tid"]
            if tid is not None and _state["open"]:
                fr = sys._current_frames().get(tid)
                if fr is not None:
                    _emit("sample " + _fmt(fr))
                time.sleep(_SAMPLE_S)
            else:
                time.sleep(0.02)
        except Exception as exc:  # noqa: BLE001
            _emit("tracer error %r" % (exc,))
            time.sleep(0.5)


if os.environ.get("DBENCH_LOADTRACE") == "1":
    threading.Thread(target = _loop, daemon = True, name = "dbench-loadtrace").start()


_IDLE_FN = {"wait", "select", "sleep", "_wait_for_tstate_lock", "accept", "recv", "recv_into", "poll", "_recv_bytes",
            "_poll", "get", "_run_once", "readline", "read", "WaitForMultipleObjects", "_wait", "dequeue", "_worker",
            "run_forever", "_recv", "wait_for", "_handle_workers", "_handle_tasks", "_handle_results", "_read_thread"}


def _allthreads():
    """DBENCH_LOADTRACE_ALL=1: every DBENCH_LOADTRACE_ALL_MS (default 100) ms, the stack of every non-idle thread
    (top frame not a wait / select / sleep), from tracer import until DBENCH_LOADTRACE_ALL_S (default 75) s later;
    then dumps torch._dynamo counters (inductor fx graph cache / AOT autograd cache hits and misses) and compile
    times, again at +150 s."""
    end = _T0 + float(os.environ.get("DBENCH_LOADTRACE_ALL_S", "75"))
    period = float(os.environ.get("DBENCH_LOADTRACE_ALL_MS", "100")) / 1000.0
    me = threading.get_ident()
    names = {}
    while time.time() < end:
        try:
            for t in threading.enumerate():
                names[t.ident] = t.name
            for tid, fr in sys._current_frames().items():
                if tid == me or names.get(tid) == "dbench-loadtrace":
                    continue
                code = fr.f_code
                fn = code.co_filename.replace("\\", "/")
                if code.co_name in _IDLE_FN or fn.endswith(("threading.py", "selectors.py", "queue.py")):
                    continue
                _emit("all %s %s" % (names.get(tid, tid), _fmt(fr)))
        except Exception as exc:  # noqa: BLE001
            _emit("all error %r" % (exc,))
        time.sleep(period)
    for wait in (0, 75):
        time.sleep(wait)
        try:
            import json
            du = sys.modules.get("torch._dynamo.utils")
            if du is None:
                _emit("counters torch._dynamo not imported")
                continue
            c = {k: dict(v) for k, v in du.counters.items() if v}
            _emit("counters " + json.dumps(c, default = str)[:6000])
            try:
                _emit("compile_times " + du.compile_times(repr = "str", aggregate = True).replace("\n", " | ")[:4000])
            except Exception as exc:  # noqa: BLE001
                _emit("compile_times error %r" % (exc,))
        except Exception as exc:  # noqa: BLE001
            _emit("counters error %r" % (exc,))


if os.environ.get("DBENCH_LOADTRACE") == "1":
    _emit("proc t0 %.3f pid %d" % (_T0, os.getpid()))
if os.environ.get("DBENCH_LOADTRACE_ALL") == "1":
    threading.Thread(target = _allthreads, daemon = True, name = "dbench-loadtrace-all").start()
