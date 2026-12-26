"""One sample: a real LemonadeServer start on flm_host.py, then model loads with a stand-in flm
that starts to listen after a set delay. usage: npu_start_sample.py CHECKOUT checks|nochecks TMP DELAYS"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

tree = Path(sys.argv[1]).resolve() / "studio" / "backend"
checks = sys.argv[2] == "checks"
delays = [float(d) for d in sys.argv[4].split(",")]
sys.path.insert(0, str(tree))
SERVE = '''
import json, os, sys, time
born = time.time()
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
a = sys.argv[1:]
if a[0] != "serve":
    print(json.dumps({"models": [{"name": "qwen3:0.6b", "label": ["reasoning"], "footprint": 0.65, "installed": True}]})); sys.exit(0)
port = int(a[a.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        b = b'{"data": []}'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
folder = os.path.dirname(os.path.abspath(__file__))
time.sleep(float(open(os.path.join(folder, "delay")).read()))
s = ThreadingHTTPServer(("127.0.0.1", port), H)
open(os.path.join(folder, "ready"), "w").write(repr(time.time()))
s.serve_forever()
'''
WRAP = '''
import importlib.util, subprocess, sys
sys.path[0] = {folder!r}
real = subprocess.Popen
class Popen(real):
    def __init__(self, cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and str(cmd[0]).replace(chr(92), "/").endswith(("/flm", "/flm.exe")):
            cmd = [getattr(sys, "_base_executable", None) or sys.executable, "-S", {serve!r}, *cmd[1:]]
        super().__init__(cmd, *a, **k)
subprocess.Popen = Popen
spec = importlib.util.spec_from_file_location("flm_host", {host!r})
m = importlib.util.module_from_spec(spec); sys.modules["flm_host"] = m; spec.loader.exec_module(m)
if not {checks!r}:
    m._is_ours = lambda *a: True
    m._port_sharer = lambda *a: None
    m._load_owner_check = lambda: None
sys.exit(m.main())
'''
tmp = Path(tempfile.mkdtemp(dir = sys.argv[3]))
npu = tmp / "cache" / "bin" / "flm" / "npu"
npu.mkdir(parents = True)
(npu / ("flm.exe" if sys.platform == "win32" else "flm")).write_text("")
(tmp / "serve.py").write_text(SERVE, encoding = "utf-8")
host = tree / "core" / "inference" / "flm_host.py"
(tmp / "flm_host.py").write_text(
    WRAP.format(folder = str(host.parent), serve = str(tmp / "serve.py"), host = str(host), checks = checks),
    encoding = "utf-8",
)
import psutil
import core.inference.managed_engine as me
from core.inference.lemonade_server import LemonadeServer
from core.inference.llama_cpp import LlamaCppBackend

if not checks:
    me._port_accepts = lambda *a, **k: True
    LlamaCppBackend._health_listener_is_ours = staticmethod(lambda *a, **k: True)
s = LemonadeServer(
    tmp / "flm_host.py", cache_dir = tmp / "cache", config_dir = tmp / "config", flm_model_dir = tmp / "flm"
)
out = {"load_ms": [], "after_ready_ms": []}
try:
    t = time.perf_counter()
    s.start(timeout = 60)
    out["start_ms"] = (time.perf_counter() - t) * 1e3
    for d in delays:
        (tmp / "delay").write_text(repr(d))
        t = time.perf_counter()
        r = s._client.post(
            f"{s.base_url}/v1/load", json = {"model_name": "qwen3-0.6b-FLM"}, headers = s.headers(), timeout = 60
        )
        now = time.time()
        if r.status_code != 200:
            out["error"] = r.text[:300]
            break
        out["load_ms"].append((time.perf_counter() - t) * 1e3)
        out["after_ready_ms"].append((now - float((tmp / "ready").read_text())) * 1e3)
    p = psutil.Process(s._process.pid)
    out["host_rss_mb"] = max(q.memory_info().rss for q in [p, *p.children(recursive = True)]) / 2**20
finally:
    s.close()
print("SAMPLE " + json.dumps(out))
