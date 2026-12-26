"""LTX-2.5 22B GGUF through Studio's own VideoBackend: LoRA strengths changed in the loaded model against fresh loads.
Prints one JSON line per step and a verdict. Needs the Studio checkout's backend on sys.path (STUDIO_BACKEND)."""
# Studio starts its text encoder with multiprocessing spawn, which imports this file again.
if __name__ == "__main__":
    import argparse, hashlib, json, os, sys, time, traceback

    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-mode", default = "")
    ap.add_argument("--speed-mode", default = "")
    ap.add_argument("--gguf", default = "distilled/ltx-2.5-22b-distilled-Q2_K.gguf")
    ap.add_argument("--repo", default = "unsloth/LTX-2.5-GGUF")
    ap.add_argument("--plan", default = "short")
    ap.add_argument("--size", default = "")
    ap.add_argument("--family", default = "ltx")
    ap.add_argument("--runs", default = "")
    ap.add_argument("--frames", type = int, default = 17)
    ap.add_argument("--out", default = "out")
    ap.add_argument("--out-json", default = "")
    a = ap.parse_args()
    if a.runs:  # family:memory mode:plan, one process each
        import subprocess

        codes = {}
        for run in a.runs.split(","):
            family, mode, plan = run.split(":")
            argv = ["--family", family, "--memory-mode", mode, "--plan", plan, "--out", os.path.join(a.out, f"{family}_{mode}")]
            print(f"RUN {run}", flush = True)
            codes[run] = subprocess.run([sys.executable, os.path.abspath(__file__), *argv]).returncode
        print(f"RUNS {codes}", flush = True)
        sys.exit(max(map(abs, codes.values())))
    if a.family == "wan":
        a.repo, a.gguf = "unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_0.gguf"
    sys.path.insert(0, os.environ.get("STUDIO_BACKEND") or os.getcwd())
    os.makedirs(a.out, exist_ok = True)
    T0 = time.time()
    ROWS = []


    def say(**k):
        k["t"] = round(time.time() - T0, 1)
        ROWS.append(k)
        print("ROW " + json.dumps(k, default = str), flush = True)


    import numpy as np
    import torch

    try:
        from auth import storage  # noqa: F401 - the server's own account tables, where the build wants them
    except Exception:
        pass
    from core.inference import diffusion_memory as dm
    from core.inference import video as V
    from core.inference import video_gallery, video_lora

    A, B = (
        ("enoky/sumi-e-ltx-2.5-lora", "SOLRICKS/LTX-2.5-BTS-Movie-Set")
        if a.family == "ltx"
        else ("ostris/wan22_5b_i2v_crush_it_lora", "wouterverweirder/wan_woven_fabric_01-lora")
    )
    CLIPS = {}
    back = V.VideoBackend()
    V._backend = back
    real_encode = back._encode_mp4


    def digest(x):
        if x is None:
            return None
        if torch.is_tensor(x):
            x = x.detach().float().cpu().numpy()
        if isinstance(x, (list, tuple)):
            x = np.stack([np.asarray(i) for i in x])
        x = np.ascontiguousarray(np.asarray(x))
        return hashlib.sha256(str((x.shape, x.dtype)).encode() + x.tobytes()).hexdigest()[:16]


    def encode(frames, fps, audio, pipe, **k):
        encode.last = {"frames": None, "audio": digest(audio)}
        try:
            arr = np.asarray(frames) if not isinstance(frames, (list, tuple)) else np.stack([np.asarray(i) for i in frames])
            encode.last["frames"] = digest(arr)
            encode.last["shape"] = list(arr.shape)
            encode.array = arr
        except Exception as exc:
            encode.last["error"] = repr(exc)
        return real_encode(frames, fps, audio, pipe, **k)


    back._encode_mp4 = encode


    def save(mp4, meta, video_id = None):
        CLIPS[video_id] = dict(encode.last, mp4 = hashlib.sha256(mp4).hexdigest()[:16], bytes = len(mp4))
        CLIPS[video_id]["array"] = getattr(encode, "array", None)
        with open(os.path.join(a.out, f"{video_id}.mp4"), "wb") as f:
            f.write(mp4)
        return {"id": video_id}


    video_gallery.save = save
    video_gallery.record_job_outcome = lambda *x, **k: None


    def dit():
        return back._state.pipe.transformer


    def factor_hash():
        """Every B, and whether every host copy an offload would go back to says the same."""
        h, stale, layers, copies = hashlib.sha256(), 0, 0, 0
        d = dit()
        kept = d.__dict__.get(dm._KEEP_ATTR) or {}
        host, owner = kept.get("host") or {}, {id(p): n for n, p in (kept.get("owner") or {}).items()}
        groups = [getattr(g, n, None) or {} for g in dm._offload_groups(d) for n in ("cpu_param_dict", dm.TOP_GROUP_HOST_ATTR)]
        for name, m in d.named_modules():
            if video_lora.SIDE_BRANCH_ADAPTER not in getattr(m, "lora_B", ()):
                continue
            w = m.lora_B[video_lora.SIDE_BRANCH_ADAPTER].weight
            now = w.detach().cpu().clone()
            h.update(name.encode() + now.contiguous().view(torch.uint8).numpy().tobytes())
            layers += 1
            for c in [host.get(owner.get(id(w)))] + [g.get(w) for g in groups]:
                if c is not None:
                    copies += 1
                    stale += not torch.equal(c.cpu(), now)
        return {"b": h.hexdigest()[:16] if layers else None, "layers": layers, "host_copies": copies, "stale": stale}


    def status():
        s = back.status()
        keep = ("offload_policy", "dtype", "speed_optims", "attention_backend", "baked_loras", "baked_lora_specs",
                "lora_fuse", "lora_strength_in_place", "switchable_loras", "memory_mode", "speed_mode")
        return {k: s.get(k) for k in keep}


    def load(loras, tag, expect = None, wait = True):
        before = id(back._state.pipe) if back._state else None
        t = time.time()
        kw = dict(gguf_filename = a.gguf, model_kind = "gguf", loras = [{"id": i, "weight": w} for i, w in loras] or None)
        if a.memory_mode:
            kw["memory_mode"] = a.memory_mode
        if a.speed_mode:
            kw["speed_mode"] = a.speed_mode
        back.begin_load(a.repo, **kw)
        while back._loading is not None:
            if back._loading.error:
                raise RuntimeError(f"load {tag}: {back._loading.error}")
            time.sleep(0.1)
        in_place = before is not None and id(back._state.pipe) == before
        row = {"step": "load", "tag": tag, "loras": loras, "s": round(time.time() - t, 1), "in_place": in_place, **factor_hash()}
        row["off"] = sum(bool(m.disable_adapters) for m in dit().modules() if hasattr(m, "lora_B"))
        free, total = torch.cuda.mem_get_info()
        row["vram_used_gib"] = round((total - free) / 2**30, 2)
        say(**row, status = status())
        if expect is not None and in_place != expect:
            FAIL.append(f"{tag}: in_place={in_place}, expected {expect}")
        if row["stale"]:
            FAIL.append(f"{tag}: {row['stale']} stale host copies")
        return row


    FAIL, LOOSE = [], []
    if not a.size:
        a.size = "768x512" if a.family == "ltx" else "x".join(
            map(str, min(V.detect_video_family(a.repo).resolution_presets, key = lambda p: p[0] * p[1])[:2])
        )
    W, H = map(int, a.size.split("x"))
    SHAPE = dict(prompt = "a red fox runs through fresh snow at dawn, soft light, footsteps crunch", seed = 11, width = W, height = H,
                 num_frames = a.frames, live_preview = False)
    if a.family == "wan":
        SHAPE["steps"] = 6


    def busy():
        return back._generate_job_active or back._encode_tail is not None


    def clip(name, stop_at = None, during = None):
        t = time.time()
        back.begin_generate(video_id = name, **SHAPE)
        fired = None
        while busy():
            step = int(back._gen.get("step") or 0)
            if stop_at is not None and fired is None and step >= stop_at:
                fired = step
                if during is None:
                    back.cancel_generate()
                else:
                    during()
            time.sleep(0.02)
        got = CLIPS.get(name)
        on = next((getattr(dit(), "transformer_blocks", None) or dit().blocks)[0].parameters()).device.type
        say(step = "clip", name = name, s = round(time.time() - t, 1), fired_at = fired, block0 = on,
            error = back._gen.get("error"), **{k: v for k, v in (got or {}).items() if k != "array"})
        if got is None and stop_at is None:
            raise RuntimeError(f"clip {name} was not saved: {back._gen}")
        return got


    def same(x, y, want = True):
        p, q = CLIPS[x], CLIPS[y]
        eq = p["frames"] == q["frames"] and p["audio"] == q["audio"] and p["frames"] is not None
        row = {"step": "compare", "a": x, "b": y, "identical": eq, "wanted": want}
        if not eq and p["array"] is not None and q["array"] is not None and p["array"].shape == q["array"].shape:
            d = np.abs(p["array"].astype(np.float32) - q["array"].astype(np.float32))
            row.update(max = float(d.max()), mean = round(float(d.mean()), 5))
        say(**row, loose = bool(LOOSE))
        if eq != want and not (want and LOOSE):
            FAIL.append(f"{x} vs {y}: identical={eq}, expected {want}")


    def factors_equal(x, y, what):
        say(step = "factors", what = what, equal = x["b"] == y["b"])
        if x["b"] != y["b"]:
            FAIL.append(f"factors {what} differ")


    try:
        g = torch.cuda.get_device_properties(0)
        say(step = "env", gpu = g.name, vram = round(g.total_memory / 2**30, 1), torch = torch.__version__,
            ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1), args = vars(a),
            sha = os.environ.get("STUDIO_SHA"))
        load([(A, 1.0)], "A1")
        clip("A1")
        if a.plan == "quick":
            row = load([(A, 0.5)], "A0.5")
            clip("A0.5")
            raise SystemExit("quick")
        if a.plan == "beside":
            half = load([(A, 0.5)], "A0.5 in place", True)
            load([(A, 0.5), (B, 0.8)], "A0.5+B0.8 swapped in", False)
            clip("two")
            clip("two again")
            off = load([(A, 0.5), (B, 0.0)], "B at 0 in place", True)
            if not 0 < off["off"] < off["layers"]:
                FAIL.append(f"layers of B alone still computed: {off['off']} of {off['layers']}")
            clip("B at 0")
            clip("B at 0 again")
            r = load([(A, 0.5), (B, 0.8)], "B back in place", True)
            clip("two back")
            back.unload()
            two = load([(A, 0.5), (B, 0.8)], "A0.5+B0.8 fresh", False)
            factors_equal(r, two, "two LoRAs after B went to 0 and back")
            back.unload()
            load([(A, 0.5)], "A0.5 fresh", False)
            clip("A0.5 fresh")
            clip("A0.5 fresh again")
            for x, y in (("two", "two again"), ("two", "two back"), ("B at 0", "B at 0 again"),
                         ("A0.5 fresh", "A0.5 fresh again"), ("B at 0", "A0.5 fresh"), ("two", "A0.5 fresh")):
                p, q = CLIPS[x], CLIPS[y]
                d = np.abs(p["array"].astype(np.float32) - q["array"].astype(np.float32))
                say(step = "difference", a = x, b = y, max = float(d.max()), mean = round(float(d.mean()), 5),
                    sound = p["audio"] == q["audio"])
            raise SystemExit("beside")
        half = load([(A, 0.5)], "A0.5 in place", True)
        clip("A0.5")
        same("A1", "A0.5", False)
        clip("stopped", stop_at = 2)  # leaves the denoiser wherever the stop caught it
        x13 = load([(A, 1.3)], "A1.3 in place after a stopped clip", True)
        clip("A1.3")
        zero = load([(A, 0.0)], "A0 in place", True)
        if zero["off"] != zero["layers"]:
            FAIL.append("strength 0 still computed")
        clip("A0")
        load([(A, 0.7)], "A0.7 in place", True)
        st = back.status()
        out = load([], "A left out", bool(st.get("switchable_loras")))
        clip("out")
        if out["in_place"]:
            same("out", "A0")
        back1 = load([(A, 1.0)], "A1 back", bool(st.get("switchable_loras")))
        clip("A1 back")
        if not back1["in_place"] and CLIPS["A1 back"]["frames"] != CLIPS["A1"]["frames"]:
            LOOSE.append("two loads with the same strength differ here")
            say(step = "loose", why = LOOSE[0])
        same("A1 back", "A1")
        # a new strength asked for while a clip runs: the clip ends, the next one has the new strength
        got = []
        clip("interrupted", stop_at = 1, during = lambda: got.append(load([(A, 0.5)], "A0.5 while a clip runs", True)))
        clip("A0.5 again")
        same("A0.5 again", "A0.5")
        if a.plan == "full":
            load([(A, 1.0), (B, 0.8)], "A1+B0.8 swapped in", False)
            load([(A, 0.5), (B, 0.8)], "A0.5+B0.8 in place", True)
            clip("two")
            load([(A, 1.0)], "B left out", bool(back.status().get("switchable_loras")))
            clip("two minus B")
            clip("two minus B again")
            p, q = CLIPS["two minus B again"], CLIPS["A1"]
            d = np.abs(p["array"].astype(np.float32) - q["array"].astype(np.float32))
            say(step = "left out beside another", identical = p["frames"] == q["frames"], max = float(d.max()), mean = round(float(d.mean()), 5))
            load([(B, 0.8)], "A for B", bool(back.status().get("switchable_loras")))
        # fresh loads to compare with
        back.unload()
        r = load([(A, 0.5)], "A0.5 fresh", False)
        factors_equal(half, r, "0.5")
        clip("A0.5 fresh")
        same("A0.5", "A0.5 fresh")
        back.unload()
        r = load([(A, 1.3)], "A1.3 fresh", False)
        factors_equal(x13, r, "1.3 after a stopped clip")
        clip("A1.3 fresh")
        same("A1.3", "A1.3 fresh")
        back.unload()
        load([], "no LoRA fresh", False)
        clip("none fresh")
        same("out", "none fresh")
        if out["in_place"]:
            same("A0", "none fresh")
        if a.plan == "full":
            back.unload()
            load([(A, 0.5), (B, 0.8)], "A0.5+B0.8 fresh", False)
            clip("two fresh")
            same("two", "two fresh")
    except SystemExit:
        pass
    except BaseException as exc:
        traceback.print_exc()
        FAIL.append(f"crash: {exc!r}")
    print("VERDICT " + ("PASS" if not FAIL else "FAIL " + json.dumps(FAIL)), flush = True)
    with open(a.out_json or os.path.join(a.out, "rows.json"), "w") as f:
        json.dump({"rows": ROWS, "fail": FAIL}, f, indent = 1, default = str)
    os._exit(1 if FAIL else 0)
