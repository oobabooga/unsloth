"""Pictures with known answers: small print at 5 font sizes on 4 page types and 3 picture sizes. Writes DIR/*.png and DIR/qa.json."""
import json, random, sys, os
from PIL import Image, ImageDraw, ImageFont
D = sys.argv[1]; os.makedirs(D, exist_ok=True)
import matplotlib
FD = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "")
F = lambda px, b=False, m=False: ImageFont.truetype(FD + ("DejaVuSansMono.ttf" if m else "DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"), px)
SIZES = [(1280, 960), (1792, 1344), (2560, 1920)]
PX = [10, 13, 16, 20, 28]
W1 = "amber birch cedar delta ember fjord grove heron inlet jetty karst lotus maple north ocean prism quilt ridge slate tidal umber vivid willow xenon yield zephyr".split()
FILL = "the shipment was logged at the depot and moved to storage before noon while the clerk signed the form and filed a copy with the office".split()
SUF = " Answer with the value only, no other words."
qa = []
def ask(img, px, q, a, kind): qa.append(dict(img=img, px=px, kind=kind, q=q + SUF, a=str(a)))
def text_page(w, h, r, name):
    im = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(im); y = 16; names = r.sample(W1, 25); k = 0; band = (h - 20) / len(PX)
    for i, px in enumerate(PX):
        f = F(px); y = 14 + i * band; ends = 14 + (i + 1) * band - px * 1.5; lines = []
        while y < ends:
            s = ""
            while d.textlength(s, f) < w - 60 - px * 8: s += r.choice(FILL) + " "
            lines.append([y, s]); y += px * 1.5
        pick = sorted(r.sample(range(len(lines)), min(3, len(lines)))); tgt = r.randrange(len(pick))
        for j, li in enumerate(pick):
            n = names[k]; k += 1; c = r.randrange(10000, 99999); p = lines[li][1].split(); cut = r.randrange(1, max(2, len(p) - 4))
            lines[li][1] = " ".join(p[:cut] + [f"code {n} is {c}"] + p[cut + 4:])
            if j == tgt: ask(name, px, f"On this page, what is the number given for 'code {n}'?", c, "text")
        for yy, s in lines: d.text((24, yy), s, fill=(20, 20, 20), font=f)
    return im
def table(w, h, r, name):
    im = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(im); band = h / len(PX); cols = ["Item", "Stock", "Price", "Weight", "Bin"]
    for i, px in enumerate(PX):
        f = F(px); y = i * band + 6; cw = min((w - 40) / 5, px * 11); rh = int(px * 1.7); n = min(12, int((band - 12) / rh) - 1); names = r.sample(W1, n)
        x0 = 20 + r.randrange(0, int(max(1, w - 40 - cw * 5)))
        rows = [cols] + [[m, r.randrange(100, 9999), f"{r.randrange(10, 999)}.{r.randrange(10, 99)}", f"{r.randrange(1, 99)}.{r.randrange(1, 9)}", f"{r.choice('ABCDEFGH')}{r.randrange(10, 99)}"] for m in names]
        for a, row in enumerate(rows):
            for b, v in enumerate(row):
                X = x0 + b * cw; Y = y + a * rh
                d.rectangle((X, Y, X + cw, Y + rh), outline=(150, 150, 150), fill=(232, 238, 246) if a == 0 else None); d.text((X + px * .4, Y + px * .2), str(v), fill="black", font=f)
        t = r.randrange(1, n + 1); c = r.randrange(1, 5)
        qa.append(dict(img=name, px=px, kind="table", q=f"In table {i + 1} from the top, what is the {cols[c]} of '{rows[t][0]}'?" + SUF, a=str(rows[t][c])))
    return im
def screen(w, h, r, name):
    im = Image.new("RGB", (w, h), (246, 247, 249)); d = ImageDraw.Draw(im); names = r.sample(W1, 25); k = 0
    d.rectangle((0, 0, w, 40), fill=(38, 50, 72)); d.text((14, 8), "Service Console", fill="white", font=F(20, True)); d.rectangle((0, 40, int(w * .14), h), fill=(226, 230, 237))
    for j, s in enumerate(["Overview", "Services", "Logs", "Billing", "Settings"]): d.text((12, 60 + j * 34), s, fill=(40, 50, 70), font=F(16))
    X0 = int(w * .16); band = (h - 60) / len(PX)
    for i, px in enumerate(PX):
        y = 52 + i * band; f = F(px, m=True); d.rounded_rectangle((X0, y, w - 14, y + band - 10), 8, fill="white", outline=(205, 210, 220)); yy = y + 8; n = 0; L = []
        while yy < y + band - 14 - px * 1.4:
            L.append(yy); yy += px * 1.45
        ts = r.sample(range(len(L)), min(3, len(L)))
        for a, yy in enumerate(L):
            p = r.randrange(1024, 65000)
            if a in ts:
                nm = names[k]; k += 1
                if a == ts[0]: ask(name, px, f"In this console, which port does the service '{nm}' listen on?", p, "screen")
            else: nm = f"task{r.randrange(1000, 9999)}"
            d.text((X0 + 10, yy), f"{r.randrange(24):02d}:{r.randrange(60):02d}:{r.randrange(60):02d} INFO {nm} listening on port {p}", fill=(30, 60, 40), font=f)
    return im
def receipt(w, h, r, name):
    im = Image.new("RGB", (w, h), (120, 104, 88)); d = ImageDraw.Draw(im); rw = int(w * .92 / len(PX)); names = r.sample(W1, 26)
    k = 0
    for i, px in enumerate(PX):
        x = int(w * .02) + i * int(w * .195); f = F(px, m=True); d.rectangle((x, 20, x + rw, h - 20), fill=(252, 250, 244)); y = 34
        d.text((x + 8, y), f"SHOP {i + 1}", fill="black", font=F(28, True)); y += 46; n = min(5, int((h - 160) / (px * 1.8))); T = r.randrange(n); tot = 0
        for a in range(n):
            nm = names[k]; k += 1; v = r.randrange(100, 9999); tot += v; s = f"{v // 100}.{v % 100:02d}"; d.text((x + 8, y), nm, fill=(30, 30, 30), font=f); d.text((x + rw - 8 - d.textlength(s, f), y), s, fill=(30, 30, 30), font=f); y += px * 1.8
            if a == T: ask(name, px, f"On the receipt of SHOP {i + 1}, what is the price of '{nm}'?", s, "receipt")
        s = f"{tot // 100}.{tot % 100:02d}"; d.text((x + 8, y + 6), "TOTAL", fill="black", font=f); d.text((x + rw - 8 - d.textlength(s, f), y + 6), s, fill="black", font=f)
    return im
for si, (w, h) in enumerate(SIZES):
    for kind, fn in dict(text=text_page, table=table, screen=screen, receipt=receipt).items():
        r = random.Random(f"{kind}{w}"); name = f"{kind}_{w}x{h}.png"; fn(w, h, r, name).save(os.path.join(D, name), optimize=True)
json.dump(qa, open(os.path.join(D, "qa.json"), "w"), indent=0)
print(len(qa), "questions", len({q["img"] for q in qa}), "pictures")
