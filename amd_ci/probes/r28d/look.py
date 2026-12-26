import hashlib, sys
import av, numpy as np
from PIL import Image
f = av.open(sys.argv[1]); h = hashlib.sha256(); n = 0; shots = []
for x in f.decode(video=0):
    a = x.to_ndarray(format="rgb24"); h.update(a.tobytes()); shots += [a] if n in (10, 62, 113) else []; n += 1
Image.fromarray(np.concatenate(shots, 1) if shots else a).save(sys.argv[2])
f = av.open(sys.argv[1]); s = f.streams.audio; v = np.concatenate([q.to_ndarray().astype(np.float64).ravel() for q in f.decode(audio=0)]) if s else np.zeros(1)
print({"frames": n, "size": shots and shots[0].shape, "sha": h.hexdigest()[:16], "audio_streams": len(s), "seconds": round(float(f.duration or 0) / 1e6, 2), "audio_rms": round(float(np.sqrt((v ** 2).mean())), 5)})
