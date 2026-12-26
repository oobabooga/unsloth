"""look.py CLIP OUT.png : facts of a clip and a picture of its frames (runs in the installation's own Python: PyAV, Pillow, numpy)."""
import hashlib, json, sys
import av, numpy as np
from PIL import Image
src, dst = sys.argv[1:3]; r = {}
with av.open(src) as c:
    v = c.streams.video[0]; r.update(codec = v.codec_context.name, pix = v.codec_context.pix_fmt, fps = float(v.average_rate or 0), range = str(v.codec_context.color_range), space = str(v.codec_context.colorspace), tags = {k: str(x)[:1500] for k, x in c.metadata.items()})
    f = [x.to_ndarray(format = "rgb24") for x in c.decode(v)]
r.update(frames = len(f), h = f[0].shape[0], w = f[0].shape[1], sha = hashlib.sha256(b"".join(x.tobytes() for x in f)).hexdigest()[:16], mean = [round(float(x.mean()), 1) for x in f[:: max(1, len(f) // 6)]], std = [round(float(x.std()), 1) for x in f[:: max(1, len(f) // 6)]])
r["moving"] = round(float(np.mean([np.abs(a.astype(int) - b.astype(int)).mean() for a, b in zip(f, f[1:])])) if len(f) > 1 else 0, 3)
with av.open(src) as c:
    if c.streams.audio:
        a = np.concatenate([x.to_ndarray().astype(np.float32).reshape(-1) for x in c.decode(c.streams.audio[0])]); s = c.streams.audio[0]; r.update(audio_codec = s.codec_context.name, rate = s.rate, ch = s.codec_context.channels, audio_s = round(float((s.duration or 0) * s.time_base), 3), audio_rms = float(np.sqrt((a ** 2).mean())), audio_peak = float(np.abs(a).max()))
k = [f[round(i * (len(f) - 1) / 5)] for i in range(6)]; w = 420; t = [Image.fromarray(x).resize((w, round(w * x.shape[0] / x.shape[1]))) for x in k]; s = Image.new("RGB", (3 * w, 2 * t[0].height))
for i, x in enumerate(t): s.paste(x, ((i % 3) * w, (i // 3) * t[0].height))
s.save(dst); print("LOOK " + json.dumps(r))
