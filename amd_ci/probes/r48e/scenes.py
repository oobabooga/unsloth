"""Eight pictures with a place for something, eight things: (picture, mark, thing or None when it is drawn here, what is asked for)."""
S = {
 "shirt": ("A plain white t-shirt on a wooden hanger in front of a grey wall, the whole shirt visible, photo", ("rect", .33, .26, .67, .66), None, "The logo from image 2 printed on the white t-shirt"),
 "mug": ("A white ceramic mug on a wooden kitchen table, close up, the mug fills the picture, photo", ("rect", .30, .32, .64, .78), None, "The logo from image 2 printed on the white mug"),
 "sign": ("An old brick wall with one blank white wooden sign in the center, photo", ("rect", .15, .27, .86, .66), None, "The sign from image 2 hanging on the brick wall"),
 "teapot": ("An empty wooden table in a bright living room, a window behind it, photo", ("ellipse", .32, .36, .70, .72), "A red ceramic teapot with white dots and a golden lid knob on a plain white background, product photo", "The teapot from image 2 standing on the table"),
 "sofa": ("A living room with a large empty beige sofa in front of a bare wall, a window on the left, wooden floor, photo", ("ellipse", .36, .42, .66, .70), "A square cushion with a teal and mustard zigzag pattern and dark blue tassels on a plain white background, product photo", "The cushion from image 2 lying on the sofa"),
 "bottle": ("An empty white marble shelf in a bathroom with a green plant on the right, photo", ("rect", .30, .24, .58, .80), "An amber glass bottle with a hexagonal black cap and a white label with three green leaves, plain light background, product photo", "The bottle from image 2 standing on the marble shelf"),
 "sweater": ("A tailor's dress form without a head wearing a plain grey sweater, in a sewing room, photo", ("rect", .16, .18, .84, .97), "A dark green knitted sweater with a row of white reindeer and red stripes across the chest, laid flat on a white background, product photo", "The sweater from image 2 on the dress form"),
 "garden": ("A garden path of flat stones between green bushes with an empty lawn in front, photo", ("ellipse", .30, .44, .70, .86), "A small grey stone statue of an owl with one wing raised and a mossy round base, plain white background, photo", "The stone owl from image 2 standing on the garden path"),
}
# The same pictures with a mark that is smaller than where the model likes to draw.
for n, where in {"shirt": ("rect", .52, .32, .64, .46), "mug": ("rect", .36, .40, .56, .62), "teapot": ("ellipse", .52, .36, .72, .56), "bottle": ("rect", .50, .22, .66, .52)}.items(): S[n + "-s"] = (S[n][0], where, *S[n][2:])
# How people ask: no "image 2".
SAY = {"shirt": "Put this logo on the shirt", "mug": "this logo on the mug", "sign": "replace the sign with this one", "teapot": "add this teapot", "sofa": "put this cushion here", "bottle": "place this product on the shelf", "sweater": "change the sweater to this one", "garden": "a stone owl like in the picture"}


def drawn(n):
    """Made-up logos."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (768, 768), "white"); d = ImageDraw.Draw(im); f = lambda s: ImageFont.load_default(s)
    if n == "shirt":
        d.ellipse((134, 84, 634, 584), outline = (20, 70, 200), width = 44); d.polygon([(384, 170), (540, 440), (228, 440)], fill = (250, 190, 20)); d.polygon([(384, 290), (450, 440), (318, 440)], fill = (220, 40, 50)); d.text((384, 670), "VORTIKA", font = f(120), fill = (20, 70, 200), anchor = "mm")
    elif n == "mug":
        d.regular_polygon((384, 330, 280), 6, fill = (20, 120, 90)); d.ellipse((264, 190, 504, 470), fill = (255, 240, 200)); d.line((384, 210, 384, 450), fill = (20, 120, 90), width = 26)
        for y in (270, 340): d.line((384, y + 50, 300, y), fill = (20, 120, 90), width = 20); d.line((384, y + 50, 468, y), fill = (20, 120, 90), width = 20)
        d.text((384, 690), "LUMPO 7", font = f(110), fill = (200, 80, 20), anchor = "mm")
    else:
        im = Image.new("RGB", (960, 640), (120, 20, 60)); d = ImageDraw.Draw(im); d.rectangle((24, 24, 936, 616), outline = (250, 210, 90), width = 14); d.text((480, 230), "NORBELLA", font = f(150), fill = (250, 210, 90), anchor = "mm"); d.text((480, 380), "BREAD & CAKE", font = f(90), fill = "white", anchor = "mm")
        for x in range(200, 800, 110): d.ellipse((x, 480, x + 70, 550), fill = (250, 210, 90))
    return im


def mark(where, size):
    from PIL import Image, ImageDraw
    w, h = size; kind, x0, y0, x1, y1 = where; m = Image.new("L", size, 0)
    getattr(ImageDraw.Draw(m), "ellipse" if kind == "ellipse" else "rectangle")((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)), fill = 255); return m
