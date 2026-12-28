"""Mouse, keys and screenshots for the X server of this sandbox: GET /shot?f=NAME | /click?x=&y= | /type?t= | /key?k=Return[&m=Control_L] | /wheel?d=1|-1&n="""
import sys, time, urllib.parse as u
from http.server import BaseHTTPRequestHandler, HTTPServer
from PIL import ImageGrab
from Xlib import X, XK, display
from Xlib.ext import xtest
d = display.Display(":77")
def key(s, mods=()):
    c = d.keysym_to_keycode(s); shift = d.keycode_to_keysym(c, 0) != s
    if c == 0 or (shift and d.keycode_to_keysym(c, 1) != s): d.change_keyboard_mapping(200, [(s, s)]); d.sync(); time.sleep(.05); c, shift = 200, False
    M = [d.keysym_to_keycode(XK.string_to_keysym(m)) for m in mods] + ([d.keysym_to_keycode(XK.XK_Shift_L)] if shift else [])
    for m in M: xtest.fake_input(d, X.KeyPress, m)
    xtest.fake_input(d, X.KeyPress, c); xtest.fake_input(d, X.KeyRelease, c)
    for m in reversed(M): xtest.fake_input(d, X.KeyRelease, m)
    d.sync(); time.sleep(.03)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        p = u.urlparse(self.path); q = {k: v[0] for k, v in u.parse_qs(p.query).items()}; r = "ok"
        if p.path == "/shot": i = ImageGrab.grab(xdisplay=":77"); i.save(q["f"]); r = str(i.size)
        if p.path in ("/click", "/move"):
            xtest.fake_input(d, X.MotionNotify, x=int(q["x"]), y=int(q["y"])); d.sync(); time.sleep(.1)
            if p.path == "/click": xtest.fake_input(d, X.ButtonPress, 1); xtest.fake_input(d, X.ButtonRelease, 1); d.sync()
        if p.path == "/dark":  # click the middle of the wide dark button, "none" when there is none
            i = ImageGrab.grab(xdisplay=":77").convert("L").resize((600, 400)); P = i.load(); rows = [(y, [x for x in range(120, 480) if P[x, y] < 100]) for y in range(100, 320)]; rows = [(y, v) for y, v in rows if len(v) > 90]
            if not rows: r = "none"
            else:
                y = rows[len(rows) // 2][0] * 4; v = rows[0][1]; x = (v[0] + v[-1]) * 2; r = f"{x},{y}"; xtest.fake_input(d, X.MotionNotify, x=x, y=y); d.sync(); time.sleep(.3); xtest.fake_input(d, X.ButtonPress, 1); d.sync(); time.sleep(.08); xtest.fake_input(d, X.ButtonRelease, 1); d.sync()
        if p.path == "/type": [key(ord(c)) for c in q["t"]]
        if p.path == "/key": key(XK.string_to_keysym(q["k"]), [q["m"]] if "m" in q else [])
        if p.path == "/wheel":
            for _ in range(int(q.get("n", 1))): b = 5 if q["d"] == "1" else 4; xtest.fake_input(d, X.ButtonPress, b); xtest.fake_input(d, X.ButtonRelease, b); d.sync(); time.sleep(.05)
        self.send_response(200); self.end_headers(); self.wfile.write(r.encode())
HTTPServer(("127.0.0.1", 9444), H).serve_forever()
