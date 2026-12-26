"""pic.py paint|mask|grow|resize IN OUT JSON: the drawings that the picture editor's canvas makes, with PIL. Prints PIC {json}."""
import json, sys
from PIL import Image, ImageDraw
op, src, dst, arg = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
im = Image.open(src).convert("RGB"); w, h = im.size
KEYS = [("green", (0, 255, 0), lambda r, g, b: g - max(r, b)), ("magenta", (255, 0, 255), lambda r, g, b: min(r, b) - g), ("blue", (0, 0, 255), lambda r, g, b: b - max(r, g))]
def cover(spread):
    s = 4; m = Image.new("L", (w * s, h * s) if w * h < 1.2e6 else (w, h), 0); f = m.size[0] / w; d = ImageDraw.Draw(m)
    for q in arg["strokes"]:
        r = q["width"] * min(w, h) * spread * f / 2; pts = [(x * w * f, y * h * f) for x, y in q["points"]]
        for a, b in zip(pts, pts[1:] or pts):
            n = max(1, int(max(abs(a[0] - b[0]), abs(a[1] - b[1])) / max(1, r / 6)))
            for i in range(n + 1):
                x, y = a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n; d.ellipse((x - r, y - r, x + r, y + r), fill = 255)
    return m.resize((w, h), Image.BOX)
out = {"w": w, "h": h}
if op == "paint":
    small = list(im.resize((160, 160)).getdata()); held = [sum(max(0, k[2](*p)) for p in small) for k in KEYS]; name, rgb, _ = KEYS[held.index(min(held))]
    im.paste(rgb, mask = cover(arg.get("spread", 1.3))); im.save(dst); out["key"] = name
elif op == "mask": cover(1.0).point(lambda v: 255 if v >= 128 else 0).save(dst)
elif op == "resize": im.resize(arg["size"], Image.LANCZOS).save(dst)
elif op == "grow":
    r = arg["ratio"]; W, H = (w, round(w / r)) if w / h > r else (round(h * r), h); W, H = max(W, w), max(H, h)
    c = Image.new("RGB", (W, H), (128, 128, 128)); at = (round((W - w) / 2), round((H - h) / 2)); c.paste(im, at); c.save(dst); out.update(W = W, H = H, at = at)
print("PIC " + json.dumps(out))
