#!/usr/bin/env python3
"""Probe: an AMD Linux host whose Vulkan finds no GPU. This tree's installers (llama.cpp on ROCm, then audio.cpp) and what
Studio then picks; Kokoro speaks, Moonshine writes it down. Observes only."""
import argparse, hashlib, importlib.util, json, os, pathlib, shutil, subprocess, sys, tempfile, time, urllib.request, zipfile

HERE = pathlib.Path(__file__).resolve().parent
RUN = "https://nightly.link/unslothai/audio.cpp/actions/runs/51954571704/audio-v0.9.9-unsloth.2-slim-3d9da090dcc9-linux-x64-slim.zip"
NAME = "audio-v0.9.9-unsloth.2-slim-3d9da090dcc9-bin-ubuntu-x64-slim.tar.gz"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = pathlib.Path)
    a = ap.parse_args(); obs = {"state": a.state}
    W = pathlib.Path(os.environ.get("AMD_CI_WORK") or tempfile.gettempdir()); D = W / f"slim_{a.state}"; (D / "pkg").mkdir(parents = True, exist_ok = True)
    os.environ["VK_DRIVER_FILES"] = os.environ["VK_ICD_FILENAMES"] = "/nonexistent/no_driver.json"  # as without mesa-vulkan-drivers
    shutil.copy(HERE / "slim_pc.py", D); (D / "src").symlink_to(pathlib.Path(a.checkout).resolve())
    for j in HERE.glob("audio-cpp-prebuilt-*.json"): shutil.copy(j, D / "pkg")
    zf = W / "slim.zip"
    if not zf.exists():
        with urllib.request.urlopen(urllib.request.Request(RUN, headers = {"User-Agent": "curl/8"})) as r, open(zf, "wb") as o: shutil.copyfileobj(r, o)
    data = zipfile.ZipFile(zf).read(NAME); obs["slim_sha256"] = hashlib.sha256(data).hexdigest(); (D / "pkg" / NAME).write_bytes(data)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy", "huggingface_hub"])
    s = importlib.util.spec_from_file_location("slim_pc", D / "slim_pc.py"); pc = importlib.util.module_from_spec(s); s.loader.exec_module(pc)
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(pc.HOME)}
    r = subprocess.run([sys.executable, str(D / "src/studio/install_llama_prebuilt.py"), "--install-dir", str(pc.HOME / "llama.cpp"), "--published-repo", "unslothai/llama.cpp", "--published-release-tag", pc.LLAMA, "--llama-tag", "latest", "--llama-backend", "rocm", "--has-rocm", "--rocm-gfx", "gfx1151"], env = env, capture_output = True, text = True)
    obs["llama_rc"] = r.returncode
    f = pc.HOME / "llama.cpp/UNSLOTH_PREBUILT_INFO.json"; obs["llama"] = {k: v for k, v in (json.loads(f.read_text()) if f.is_file() else {"log": (r.stdout + r.stderr)[-1200:]}).items() if k in ("asset", "backend", "ggml_tree", "log")}
    for n in ("first", "again"):
        rec = pc.installer(n, a); obs[n] = {k: rec.get(k) for k in ("install_kind", "accelerator", "backend", "asset", "detected_accelerator", "slim_refused")}
    obs["steps"] = [json.loads(l) for l in (D / "results.jsonl").read_text().splitlines()]
    server = next(p for p in (pc.HOME / "audio.cpp").rglob("audiocpp_server") if "full" not in p.relative_to(pc.HOME / "audio.cpp").parts)
    pick = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(D / 'src/studio/backend')!r}); from core.inference.audio_cpp_server import select_backend; print('PICK', select_backend({str(server)!r}, False))"], env = env, capture_output = True, text = True)
    obs["studio_picks"] = next((l[5:] for l in pick.stdout.splitlines() if l.startswith("PICK ")), (pick.stdout + pick.stderr)[-500:])
    v = subprocess.run([str(server), "--list-devices"], capture_output = True, text = True, cwd = server.parent); obs["devices"] = (v.stdout + v.stderr)[-500:]
    a.out.write_text(json.dumps(obs, indent = 1))
    from huggingface_hub import hf_hub_download
    for m in ("kokoro", "moonshine", "ace_step"): hf_hub_download(pc.MODELS[m][2], pc.MODELS[m][3], local_dir = D / "models")
    be = obs["studio_picks"] if obs["studio_picks"] in ("hip", "cpu", "vulkan") else "cpu"
    runs = {}
    pc.server = lambda kind: server
    for m, body, path in (("kokoro", {"model": "m", "input": pc.TEXT, "seed": 42}, "/v1/audio/speech"), ("ace_step", {"model": "m", "request": pc.MUSIC}, "/v1/tasks/run")):
        S = pc.Server("slim", m, be); t = []
        try:
            for _ in range(3):
                x = time.time(); st, d = pc.ask(S.port, "POST", path, json.dumps(body).encode()); t.append(round(time.time() - x, 2))
                if st != 200: break
            runs[m] = {"status": st, "seconds": t}
            if m == "kokoro" and st == 200: pc.to16k(pc.wav_of(d), D / "h.wav")
        except Exception as e: runs[m] = {"error": f"{e!r} {S.tail()}"}
        finally: S.close()
    try: runs["heard"] = pc.hear("slim", be, D / "h.wav")
    except Exception as e: runs["heard"] = repr(e)
    import difflib
    runs["words_right"] = round(difflib.SequenceMatcher(None, pc.words(pc.TEXT), pc.words(runs["heard"])).ratio(), 3)
    obs["runs"] = runs; a.out.write_text(json.dumps(obs, indent = 1))


if __name__ == "__main__": main()
