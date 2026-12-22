import sys, numpy as np
from PIL import Image, ImageDraw
def page(w, h):
    im = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(im); rng = np.random.default_rng(0); y = 4
    while y < h - 14:
        d.text((4, y), " ".join(f"{rng.integers(1e5):05d} item{rng.integers(99)} ${rng.integers(999)}" for _ in range(w // 110)), fill="black"); y += 16
    d.ellipse((w * .6, h * .6, w * .95, h * .95), fill=(200, 40, 40)); return im
if __name__ == "__main__": open(sys.argv[3], "wb").write(page(int(sys.argv[1]), int(sys.argv[2])).tobytes())
