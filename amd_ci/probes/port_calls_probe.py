"""Probe: cost of each call the port check makes, and of the direct Windows tables. Observes only."""
import argparse, ctypes, json, socket, statistics as S, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True, type = Path); ap.add_argument("--out", required = True, type = Path)
args = ap.parse_args()
obs = {"state": args.state, "ms": {}, "notes": {}, "errors": []}
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
# sys.executable may be a venv launcher, so the listener is its child, as for flm_host itself.
p = subprocess.Popen([sys.executable, "-c", f"import socket,time;s=socket.create_server(('127.0.0.1',{port}));time.sleep(600)"])
for _ in range(200):
    try:
        socket.create_connection(("127.0.0.1", port), 0.1).close(); break
    except OSError: time.sleep(0.05)
t = time.perf_counter(); import psutil; obs["ms"]["import psutil"] = [(time.perf_counter() - t) * 1e3]


def rec(name, f, n = 15):
    r = []
    try:
        for _ in range(n):
            t = time.perf_counter(); v = f(); r.append((time.perf_counter() - t) * 1e3)
        obs["ms"][name] = r
        return v
    except Exception as e:  # noqa: BLE001
        obs["errors"].append(f"{name}: {type(e).__name__}: {e}")


def table(family):
    iphlp = ctypes.windll.iphlpapi
    size = ctypes.c_ulong(0)
    iphlp.GetExtendedTcpTable(None, ctypes.byref(size), False, family, 3, 0)
    for _ in range(5):
        buf = (ctypes.c_ubyte * (size.value + 4096))(); size = ctypes.c_ulong(len(buf))
        rc = iphlp.GetExtendedTcpTable(buf, ctypes.byref(size), False, family, 3, 0)
        if rc == 0: break
    n = ctypes.c_ulong.from_buffer(buf).value
    w = 6 if family == 2 else 14
    d = (ctypes.c_ulong * (n * w)).from_buffer(buf, 4)
    return [tuple(d[i * w:(i + 1) * w]) for i in range(n)]


root = psutil.Process(p.pid)
rec("psutil.Process(pid)", lambda: psutil.Process(p.pid))
rec("root.net_connections(inet)", lambda: root.net_connections(kind = "inet"))
kids = rec("root.children(recursive)", lambda: psutil.Process(p.pid).children(recursive = True))
obs["notes"]["children"] = len(kids or [])
if kids: rec("child.net_connections(inet)", lambda: kids[0].net_connections(kind = "inet"))
g = rec("psutil.net_connections(inet)", lambda: psutil.net_connections(kind = "inet"))
rec("psutil.net_connections(tcp4)", lambda: psutil.net_connections(kind = "tcp4"))
obs["notes"]["connections"] = len(g or []); obs["notes"]["processes"] = len(psutil.pids())
who = [c.pid for c in g or [] if c.laddr and c.laddr.port == port and c.status == "LISTEN"]
obs["notes"]["holders"] = who; obs["notes"]["root"] = p.pid
if who:
    rec("holder.parent()", lambda: psutil.Process(who[0]).parent())
    rec("holder.ppid()", lambda: psutil.Process(who[0]).ppid())
if sys.platform == "win32":
    rows = rec("GetExtendedTcpTable listeners v4", lambda: table(2))
    rec("GetExtendedTcpTable listeners v6", lambda: table(23))
    obs["notes"]["direct holders"] = [r[5] for r in rows or [] if socket.ntohs(r[2] & 0xFFFF) == port]
sys.path.insert(0, str(args.checkout / "studio" / "backend"))
try:
    from core.inference.llama_cpp import LlamaCppBackend as L
    rec("whole check", lambda: L._health_listener_is_ours(p, port))
    sys.path.insert(0, str(args.checkout / "studio" / "backend" / "core" / "inference"))
    import flm_host as fh
    rec("flm_host._port_sharer", lambda: fh._port_sharer(p, port))
except Exception as e:  # noqa: BLE001
    obs["errors"].append(f"check: {type(e).__name__}: {e}")
for k in kids or []: k.kill()
p.kill()
import httpx
c = httpx.Client(trust_env = False)


def refused(connect):
    try: c.get(f"http://127.0.0.1:{port}/x", timeout = httpx.Timeout(2.0, connect = connect))
    except httpx.HTTPError: pass


time.sleep(0.5)
for w in (2.0, 0.25, 0.1, 0.03): rec(f"httpx to a closed port, connect wait {w}", lambda: refused(w), 5)
args.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
for k, v in obs["ms"].items(): print(f"{k:50s} {S.median(v):8.2f} ms")
print(obs["notes"], obs["errors"])
