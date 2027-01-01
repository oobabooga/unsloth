"""fast_one.py OUT WORK TREE REF: FastWan 2.2 5B as a GGUF file in Unsloth Studio of one git ref, installed WITHOUT PyTorch by its own installer (unless WORK/TREE has it already). Everything below WORK."""
import base64, hashlib, os, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent; O, W, T, R_ = sys.argv[1:5]
if not (Path(O) / f"install_{T}_0.json").exists():
    if subprocess.run([sys.executable, "-u", str(H / "rel_one.py"), O, W, T, R_, "install", "0"]).returncode: print("VERDICT TEST ERROR the installer failed\nDONE exit 2", flush=True); sys.exit(2)
src = (H / "rel_one.py").read_text(encoding="utf-8"); __file__ = str(H / "rel_one.py"); sys.argv = ["rel_one.py", O, W, T, R_, "pass", "fast"]; exec(compile(src[:src.index("\nfor d in (HOME, STUDIO, TMP)")], "rel_one.py", "exec"))
FAST = ("Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF", "FastWan2.2-TI2V-5B-q6_k.gguf"); WAN = ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf")
P = ["A hot air balloon drifts over green hills at sunrise, slow aerial shot", "A small sailing boat on calm blue water, white clouds, the camera moves slowly closer", "The balloon rises slowly, the camera follows it"]


class Fast(Day):
    def made(self, name, prompt, want=None, **more):
        b = {"prompt": prompt, "seed": 7, "num_frames": 33, "width": 1280, "height": 704, **more}; b = {k: v for k, v in b.items() if v is not None}; t = time.time(); c, a = self.a.call("POST", "/api/inference/video/generate", b, timeout=300)
        if c != 200: raise RuntimeError(f"HTTP {c} {str(a)[:600]}")
        g = poll(lambda: self.a.ok("GET", "/api/inference/video/generate-progress"), lambda g: not g.get("active") and (g.get("phase") in ("completed", "failed") or g.get("error")), 1800, 0.25); s = time.time() - t
        if g.get("phase") != "completed" or not g.get("video"): raise RuntimeError(str(g)[:700])
        v = g["video"]; d = self.a.raw("GET", f"/api/inference/video/gallery/{v['id']}/file")[1]; (OUT.parent / f"{TREE}_{name}.mp4").write_bytes(d); r = {"s": s, "file": f"{TREE}_{name}.mp4", "bytes": len(d), **{k: v.get(k) for k in ("steps", "guidance", "width", "height", "num_frames", "conditioning", "sampler", "seed")}}
        if want and (r["steps"], r["guidance"]) != want: raise RuntimeError(f"not {want}: {r}")
        r["sha"] = hashlib.sha256(d).hexdigest()[:12]; r["gallery"] = next((x.get("sampler") for x in self.listed() if x.get("id") == v["id"]), "no entry"); r["log"] = [l[-90:] for l in self.st.log.read_text(encoding="utf-8", errors="replace").splitlines() if "sampling using" in l][-1:]; say("CLIP", name, r)
        return r
    def listed(self): q = self.a.ok("GET", "/api/inference/video/gallery"); return q if isinstance(q, list) else next((x for x in q.values() if isinstance(x, list)), [])


def uni(r, sampler, word):
    # The engine's own lines are not in Studio's log: frames() shows that the sampler really changed.
    if r["sampler"] != sampler or r["gallery"] != sampler: raise RuntimeError(f"not {sampler}: {r}")
    return r


def frames(a, b, same):
    """Decoded frames of two clips against each other."""
    q = [str(OUT.parent / f"{TREE}_{n}.mp4") for n in (a, b)]
    d = in_env(f"import av, json, numpy as np; V = [np.stack([f.to_ndarray(format='rgb24') for f in av.open(p).decode(video=0)]).astype(np.int16) for p in {q!r}]; d = V[0] - V[1]; print('JSON' + json.dumps([int(abs(d).max()), round(float(abs(d).mean()), 3), round(float(V[0].mean()), 1), round(float(V[1].mean()), 1), len(V[0])]))")
    say("FRAMES", a, b, "largest, mean difference, means, frames:", d)
    if (d[0] == 0) != same: raise RuntimeError(f"{a} and {b}: {d}")
    return {"s": 0, "device": str(d)}


for d in (HOME, STUDIO, TMP): d.mkdir(parents=True, exist_ok=True)
ENV = make_env(); code = 2; WORD = None; day = None; word = Path(WORK) / TREE / "word.txt"
try:
    WORD = word.read_text() if word.exists() else None; day = Fast(TREE); word.write_text(WORD); S = day.step
    if S("Wan 2.2 5B: load", lambda: day.lod("video", WAN)):
        if os.environ.get("EXPECT") == "euler":
            first = S("Old engine, nothing asked", lambda: uni(day.made("old_plain", P[0], (20, 5.0)), "euler", "euler")); again = S("Old engine, unipc asked", lambda: uni(day.made("old_unipc", P[0], (20, 5.0), sampler="unipc"), "euler", "euler"))
            def quiet():
                l = [x[-200:] for x in day.st.log.read_text(encoding="utf-8", errors="replace").splitlines() if "native_server_unsupported" in x or "unipc" in x.lower()]
                if l: raise RuntimeError(str(l[:3]))
                return {"s": 0}
            S("Old engine, both clips the same", lambda: frames("old_plain", "old_unipc", True))
            S("Old engine, no word about it in the log", quiet)
        else:
            S("Wan: nothing asked", lambda: uni(day.made("wan_unipc", P[0], (20, 5.0)), "unipc", "unipc"))
            S("Wan: euler asked, as a restored old clip", lambda: uni(day.made("wan_euler", P[0], (20, 5.0), sampler="euler"), "euler", "euler"))
            S("Wan: unipc asked, same seed again", lambda: uni(day.made("wan_unipc_again", P[0], (20, 5.0), sampler="unipc"), "unipc", "unipc"))
            def start():
                png = OUT.parent / "start.png"; in_env(f"import av, json; c = av.open({str(OUT.parent / (TREE + '_wan_unipc.mp4'))!r}); f = [x for x in c.decode(video=0)][16]; f.to_image().save({str(png)!r}); print('JSON' + json.dumps([f.width, f.height]))")
                return uni(day.made("wan_start", P[2], (20, 5.0), first_frame="data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()), "unipc", "unipc")
            S("Wan: from a start picture", start)
            S("UniPC and Euler differ", lambda: frames("wan_unipc", "wan_euler", False)); S("UniPC again is the same clip", lambda: frames("wan_unipc", "wan_unipc_again", True))
    day.clear()
    if os.environ.get("EXPECT") != "euler" and S("FastWan: load", lambda: day.lod("video", FAST)):
        def fast(): r = day.made("fastwan", P[0], (3, 1.0)); return r if r["sampler"] != "unipc" and "unipc" not in str(r["log"]).lower() else (_ for _ in ()).throw(RuntimeError(f"unipc on FastWan: {r}"))
        S("FastWan keeps its own steps", fast)
    code = 1 if FAIL else 0
except Exception as e: RES["test error"] = repr(e)[:2500]; say("TEST FAILED", TREE, repr(e)[:2500])
finally:
    L = []
    if day:
        say("left after stop:", day.st.stop()); L = [re.sub(r"\x1b\[[0-9;]*m", "", l)[:600] for l in day.st.log.read_text(encoding="utf-8", errors="replace").splitlines()]
        for l in [l for l in L if re.search(r"sampling using|get_sigmas|video\.dmd", l)][:12]: say("ENGINE", l)
        bad = [l for l in L if re.search(r'"level": "(error|critical)"|Traceback|\bERROR\b|\[error|out of memory|DeviceLost|application control', l, re.I)]; day.R["log errors"] = bad[:40]; day.R["downloaded GB"] = round(DOWN[0] / 1e9, 2); (OUT.parent / f"fast_{TREE}.json").write_text(json.dumps(day.R, indent=1))
        for l in bad[:12]: say("LOG ERROR", TREE, l)
        for k, v in day.R["steps"].items(): print("TABLE |", k, "|", v.get("s"), "|", v.get("steps", ""), "|", str(v.get("error") or v.get("file") or v.get("device") or "")[:200], "|")
    print("VERDICT", {0: "PASS", 1: "FAIL", 2: "TEST ERROR"}[code], FAIL, RES.get("test error") or "", "\nDONE exit", code, flush=True)
sys.exit(code)
