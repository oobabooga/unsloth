"""Wan 2.2 TI2V 5B, 1280x704x41, Studio bf16, same noise per prompt: 20 steps with shift 5, shift 8 (today) and the other program's list, against 100-step references with shift 5 and shift 8.
Rule fixed before the run: lower mean LPIPS to the converged reference over the prompts and at least 3 of 4 prompts in the same direction, else no change; references far apart = no result."""
import json, os, re, subprocess, sys, time
from pathlib import Path
R = Path(os.environ["ROOT"]); OUT = Path(os.environ["OUT"]); J = Path(__file__).parent; sys.path.insert(0, str(J))
import paths, ws_client as bench
NEG = '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'
LIMIT = float(os.environ.get("LIMIT_MIN", "120")) * 60; JT0 = float(os.environ.get("JOB_T0") or time.time())
OTHER = json.load(open(J / "other.json")); CTL = R / "ws_ctl.json"; USED = R / "ws_used.jsonl"; CL = R / "clips"; CL.mkdir(exist_ok=True)
PY = os.environ["BENCH_STUDIO_PY"]; LP = R / "lp"
P = [("fast", "A mountain biker races down a narrow forest trail at full speed, jumping over roots and turning sharply, dirt and leaves flying up from the wheels, tracking camera shot, bright daylight."),
     ("face", "Close-up of an invented middle-aged woman with short curly grey hair and freckles, she turns her head towards the camera, smiles and blinks, soft window light, shallow depth of field, natural skin texture."),
     ("text", "A small bakery shop front at dusk, a wooden sign above the door reads \"FRESH BREAD\" in white letters, detailed brick wall, bread loaves in the lit window, a person walks past, slow push-in camera."),
     ("calm", "A calm mountain lake at sunrise, thin mist drifts slowly over the still water, pine trees on the far shore, soft pastel sky, static camera.")]
ARMS = [("ref5", {"shift": 5.0}, 100), ("ref8", {"shift": 8.0}, 100), ("s5", {"shift": 5.0}, 20), ("s8", {"shift": 8.0}, 20), ("other", {"sigmas": OTHER}, 20)]
assert len(OTHER) == 21 and OTHER[-1] == 0
ONLY = os.environ["WS_PROMPTS"].split(","); P = [p for p in P if p[0] in ONLY]; assert len(P) == len(ONLY)
lp = OUT / "server_ws.log"; log = open(lp, "w"); res = []; done = []; err = None
def clip(srv, name, text, arm, ctl, steps, frames=41, seed=7):
    CTL.write_text(json.dumps(ctl)); n0 = len(USED.read_text().splitlines()) if USED.exists() else 0
    o = srv.run(dict(prompt=text, width=1280, height=704, num_frames=frames, fps=24, steps=steps, guidance=5.0, negative_prompt=NEG, seed=seed))
    u = [json.loads(x) for x in (USED.read_text().splitlines() if USED.exists() else [])[n0:]]; assert u and len(u[-1]["sigmas"]) == steps + 1, ("schedule hook did not run", u)
    v = (o["resp_meta"].get("final") or {}).get("video") or {}; (CL / f"{name}__{arm}.mp4").write_bytes(srv.s.get(srv.base + f"/api/inference/video/gallery/{v['id']}/file", timeout=600).content)
    r = {"prompt": name, "arm": arm, "steps": steps, "s": round(o["total_s"], 1), "s_per_step": o.get("s_per_step"), "calls": len(u), "sigmas_head": u[-1]["sigmas"][:3], "sigmas_tail": u[-1]["sigmas"][-3:], "t_tail": u[-1]["timesteps"][-2:], "at_min": round((time.time() - JT0) / 60, 1)}
    res.append(r); print("WS_CLIP", json.dumps(r), flush=True); json.dump(res, open(OUT / "clips.json", "w"), indent=1)
def score(names, tag):
    return subprocess.run([PY, "-u", str(J / "wansched_score.py"), str(CL), str(OUT), tag, ",".join(names)], env={**os.environ, "PYTHONPATH": str(LP), "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}).returncode
srv = bench.Studio(0, {"load": {"model_path": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "transformer_quant": "none", "text_encoder_quant": "none"}, "env": {"WS_CTL": str(CTL), "WS_USED": str(USED)}}, log, video=True)
try:
    ld = srv.load(); print("LOADED", round(ld["load_s"], 1), json.dumps(ld["status"])[:1500], flush=True)
    for a, c, _ in ARMS:                               # dry: every schedule kind at a few steps, then the scorer, before the long part
        clip(srv, "dry", P[0][1], a, c, 20 if a == "other" else 2, frames=5)
    clip(srv, "dry", P[0][1], "again", {"shift": 8.0}, 2, frames=5)
    assert score(["dry"], "dry") == 0, "scorer failed"
    longest = 0
    for i, (name, text) in enumerate(P):
        left = LIMIT - (time.time() - JT0)
        if i and left < longest * 1.03 + 240:
            print("WS_DROP", name, f"left {left/60:.1f} min, one prompt takes {longest/60:.1f} min", flush=True); continue
        t = time.time()
        for a, c, n in ARMS: clip(srv, name, text, a, c, n)
        longest = max(longest, time.time() - t); done.append(name)
    if LIMIT - (time.time() - JT0) > 420: clip(srv, P[0][0], P[0][1], "again", {"shift": 8.0}, 20)       # the same clip twice: the noise of the measurement
except Exception as e:  # noqa: BLE001
    err = repr(e)[:1500]; print("WS_ERROR", err, flush=True)
rc = score(done, "final") if done else 1               # 
srv.close(); log.close()
for x in re.findall(r'"event": "([^"]*(?:vae_untiled|diffusion\.loaded|video\.loaded|engagement|step_cache|flow shift)[^"]*)', lp.read_text(errors="replace"))[:24]: print("LOG", x[:500], flush=True)
for f in OUT.glob("*_dry.*"): f.unlink()
print("WANSCHED_DONE", err is None and rc == 0 and len(done) == len(P), "prompts", done, flush=True)
sys.exit(0 if err is None and rc == 0 else 1)
