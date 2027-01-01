"""Test scenes: (source prompt, where the mark is in parts of the picture, what Inpaint is asked for)."""
SCENES = {
    "mug": ("A wooden kitchen table with a white ceramic mug in the center, morning light from a window, photo", ("ellipse", .30, .28, .74, .80), "A red apple"),
    "sofa": ("A living room with a large empty beige sofa, a window on the left, wooden floor, photo", ("ellipse", .32, .40, .70, .72), "An orange cat sleeping on the sofa"),
    "lake": ("A calm mountain lake at sunset, pine trees on the shore, photo", ("ellipse", .30, .62, .68, .88), "A small red rowing boat on the water"),
    "sign": ("An old brick wall with one blank white wooden sign in the center, photo", ("rect", .22, .28, .78, .70), "A white wooden sign with the text \"OPEN\" in black letters"),
    "tulips": ("A glass vase with yellow tulips on a windowsill, rain outside, photo", ("ellipse", .18, .04, .82, .55), "Purple lavender flowers"),
    "road": ("A country road through green fields under a blue sky with a few clouds, photo", ("ellipse", .52, .06, .88, .42), "A colorful hot air balloon in the sky"),
    "car": ("A parked blue car in front of a yellow house, side view, photo", ("rect", .06, .40, .94, .90), "A green delivery van parked in front of the house"),
    "cake": ("A plate with a slice of chocolate cake on a marble table, seen from above, photo", ("ellipse", .22, .22, .78, .78), "A bowl of ramen noodles with an egg"),
}


def mark(where, size, reach = 0):
    from PIL import Image, ImageDraw
    w, h = size; kind, x0, y0, x1, y1 = where; m = Image.new("L", size, 0)
    getattr(ImageDraw.Draw(m), "ellipse" if kind == "ellipse" else "rectangle")((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)), fill = 255); return m


def extend(img, pct = 25, left = True, right = True, top = False, bottom = False):
    """The canvas and the mark the Images page sends for Extend: border pixels drawn out, a strip of 2% redrawn."""
    from PIL import Image
    w, h = img.size; px, py = round(pct / 100 * w), round(pct / 100 * h); l, r, t, b = (px if left else 0), (px if right else 0), (py if top else 0), (py if bottom else 0)
    c = Image.new("RGB", (w + l + r, h + t + b)); c.paste(img, (l, t)); near = Image.NEAREST
    if l: c.paste(img.crop((0, 0, 1, h)).resize((l, h), near), (0, t))
    if r: c.paste(img.crop((w - 1, 0, w, h)).resize((r, h), near), (l + w, t))
    if t: c.paste(c.crop((0, t, c.width, t + 1)).resize((c.width, t), near), (0, 0))
    if b: c.paste(c.crop((0, t + h - 1, c.width, t + h)).resize((c.width, b), near), (0, t + h))
    o = round(min(w, h) * .02); m = Image.new("L", c.size, 255)
    m.paste(0, (l + (o if l else 0), t + (o if t else 0), l + w - (o if r else 0), t + h - (o if b else 0))); return c, m
