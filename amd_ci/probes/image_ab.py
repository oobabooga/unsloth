"""Several images opened in one reply: does the model know which picture is which file? Only the naming differs. Raw llama-server with the vision file, one reply per case, checked by code."""
import argparse, base64, collections, concurrent.futures as cf, io, json, os, random, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--mmproj", default="mmproj-F16.gguf")
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--slots", type=int, default=4); ap.add_argument("--ngl", default="99")
ap.add_argument("--arms", default=""); ap.add_argument("--think", default="0"); ap.add_argument("--port", type=int, default=18190); ap.add_argument("--limit-min", type=float, default=100)
a = ap.parse_args(); T0 = time.time()
from PIL import Image, ImageDraw, ImageFont
MANY = "Images returned by earlier tool calls in this conversation:"; ONE = "Images returned by the tool call above:"
TOOL = {"type": "function", "function": {"name": "view_image", "description": "Open an existing image in this conversation's working directory and see its pixels.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to the image file"}}, "required": ["path"]}}}
def font(n):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        try: return ImageFont.truetype(f, n)
        except OSError: pass
    return ImageFont.load_default(n)
SHOPS = "Alder Bakery|Birch Books|Cedar Cycles|Dune Dairy|Elm Electric|Fern Flowers|Grove Grocer|Harbor Hats|Iris Imports|Juniper Jam|Kestrel Kites|Linden Lamps".split("|")
def picture(shop, total, no):
    im = Image.new("RGB", (640, 420), "white"); d = ImageDraw.Draw(im); d.rectangle((12, 12, 628, 408), outline="black", width=4)
    d.text((40, 40), shop, fill="black", font=font(46)); d.text((40, 130), f"Items: {no}", fill="gray", font=font(30)); d.line((40, 200, 600, 200), fill="black", width=3); d.text((40, 250), f"TOTAL {total}", fill="black", font=font(64))
    b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
NAMES = {"scans": [f"scan_{i:02d}.png" for i in (7, 3, 12, 1, 9, 5, 11, 2, 8)], "photos": ["IMG_4471.jpg", "IMG_4466.jpg", "IMG_4480.jpg", "IMG_4459.jpg", "IMG_4475.jpg", "IMG_4462.jpg", "IMG_4488.jpg", "IMG_4469.jpg", "IMG_4491.jpg"], "words": ["inbox/march.png", "inbox/blue-folder.png", "inbox/desk.png", "inbox/late.png", "inbox/copy-b.png", "inbox/from-ana.png", "inbox/till.png", "inbox/misc.png", "inbox/extra.png"]}
def case(n, kind, rep):
    r = random.Random(f"{n}{kind}{rep}"); shops = r.sample(SHOPS, n); totals = r.sample(range(112, 987), n)
    return [(NAMES[kind][i], shops[i], totals[i], r.randint(2, 30)) for i in range(n)]
def cases():
    out = {}
    for n in (2, 3, 4, 6, 8):
        for kind in NAMES:
            f = case(n, kind, 0); names = [x[0] for x in f]; r = random.Random(f"q{n}{kind}"); pick = f[r.randrange(n)]; ask = r.sample(names, n)
            out[f"all totals|{n}.{kind}"] = (f, "Open these images: " + ", ".join(names) + ". Then write one line per file with its total, like `name: total`, nothing else.", {x[0]: str(x[2]) for x in f}, n)
            out[f"which file|{n}.{kind}"] = (f, "Open these images: " + ", ".join(names) + f". Which file is the receipt from {pick[1]}? Answer with the file name only.", pick[0], n)
            out[f"one total|{n}.{kind}"] = (f, "Open these images: " + ", ".join(names) + f". What is the total in {pick[0]}? Answer with the number only.", str(pick[2]), n)
    for kind in NAMES:      # nine opened, the oldest four no longer shown
        f = case(9, kind, 1); names = [x[0] for x in f]; r = random.Random(f"k{kind}"); pick = f[4 + r.randrange(5)]
        out[f"five of nine shown|which.{kind}"] = (f, "Open these images: " + ", ".join(names) + f". Which file is the receipt from {pick[1]}? Answer with the file name only.", pick[0], 5)
        out[f"five of nine shown|total.{kind}"] = (f, "Open these images: " + ", ".join(names) + f". What is the total in {pick[0]}? Answer with the number only.", str(pick[2]), 5)
    return out
img = lambda x: {"type": "image_url", "image_url": {"url": picture(*x[1:])}}
txt = lambda t: {"type": "text", "text": t}
def messages(arm, f, ask, shown):
    call = lambda i, x: {"id": f"call_{i}", "type": "function", "function": {"name": "view_image", "arguments": json.dumps({"path": x[0]})}}
    out = [{"role": "user", "content": ask}]; res = (lambda x: "Opened image.") if arm in ("today", "note") else (lambda x: f"Opened {x[0]}.")
    if arm == "one_by_one":
        for i, x in enumerate(f):
            out += [{"role": "assistant", "content": "", "tool_calls": [call(i, x)]}, {"role": "tool", "tool_call_id": f"call_{i}", "name": "view_image", "content": "Opened image."}]
            if i >= len(f) - shown: out.append({"role": "user", "content": [txt(ONE), img(x)]})
        return out
    out.append({"role": "assistant", "content": "", "tool_calls": [call(i, x) for i, x in enumerate(f)]})
    out += [{"role": "tool", "tool_call_id": f"call_{i}", "name": "view_image", "content": res(x)} for i, x in enumerate(f)]
    s = f[len(f) - shown:]; lead = MANY + (f" ({shown} of {len(f)})" if shown < len(f) else "")
    if arm in ("note", "note_result"): lead += " " + ", ".join(x[0] for x in s) + (", in this order")
    parts = [txt(lead)]
    for x in s: parts += [txt(f"\nImage file {x[0]}:\n"), img(x)] if arm in ("label", "label_result") else [img(x)]
    return out + [{"role": "user", "content": parts}]
ARMS = a.arms.split(",") if a.arms else ["today", "result", "note", "note_result", "label_result", "one_by_one"]
def judge(name, text, want, f):
    t = text.replace("*", "").replace("`", "")
    if isinstance(want, dict): return sum(bool(re.search(re.escape(n) + r"\W{1,6}(?:total\W{1,3})?" + v + r"(?!\d)", t, re.I)) for n, v in want.items()) / len(want)
    others = [x[0] for x in f if x[0] != want] if name.startswith("which") or "which" in name else [str(x[2]) for x in f if str(x[2]) != want]
    return float(want in t and not any(o in t for o in others))
C = cases()
from huggingface_hub import hf_hub_download
os.makedirs(a.out, exist_ok=True)
mm = hf_hub_download(a.repo, a.mmproj); parts = re.search(r"-00001-of-(\d{5})", a.file)
for i in range(2, int(parts[1]) + 1) if parts else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{i:05d}-of-"))
model = a.file if os.path.exists(a.file) else hf_hub_download(a.repo, a.file)
srv = subprocess.Popen([a.server, "-m", model, "--mmproj", mm, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 12288), "-ngl", a.ngl, "--jinja", "--no-webui", "--no-warmup"],
                       stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=1800).read())
try:
    for _ in range(400):
        if srv.poll() is not None: sys.exit("server died\n" + open(f"{a.out}/server.log").read()[-3000:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3); break
        except Exception: time.sleep(2)
    def run(job):
        seed, think, name, arm = job
        if time.time() - T0 > a.limit_min * 60: return None
        f, ask, want, shown = C[name]; msgs = messages(arm, f, ask, shown)
        body = {"messages": msgs, "tools": [TOOL], "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 3407 + seed, "max_tokens": 3000 if think else 300, "chat_template_kwargs": {"enable_thinking": bool(think)}}
        t = time.time()
        try: m = post("/v1/chat/completions", body); err = None
        except Exception as e: m, err = None, f"{type(e).__name__}: {e} {getattr(e, 'read', lambda: b'')()[:300]}"
        msg = m["choices"][0]["message"] if m else {}; text = msg.get("content") or ""
        did = "error" if not m else "again" if msg.get("tool_calls") else "right" if judge(name, text, want, f) == 1 else "wrong"
        return dict(name=name.split("|")[0], case=name, arm=arm, seed=seed, think=think, did=did, share=judge(name, text, want, f) if m else 0, text=text[:500], prompt=m and m["usage"]["prompt_tokens"], gen=m and m["usage"]["completion_tokens"], s=round(time.time() - t, 1), err=err)
    jobs = [(s, int(th), n, arm) for s in range(a.seeds) for th in a.think.split(",") for n in C for arm in ARMS]
    rows = []
    with cf.ThreadPoolExecutor(a.slots) as ex, open(f"{a.out}/rows.jsonl", "w") as f:
        for r in ex.map(run, jobs):
            if r: rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
finally:
    srv.terminate()
print(f"{len(rows)} of {len(jobs)} replies in {time.time()-T0:.0f}s; errors {sum(bool(r['err']) for r in rows)}")
for r in [r for r in rows if r["err"]][:3]: print("ERR", r["err"][:300])
