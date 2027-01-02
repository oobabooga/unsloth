"""Starts this checkout's Studio, opens pages, rests, measures the server, opens the pages again."""
import argparse, json, os, re, secrets, subprocess, sys, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(line_buffering=True)
import unsloth_cli, studio  # noqa: F401,E401  records this tree for the import audit
import psutil
art = a.out.parent / f"shots_{a.state}"; art.mkdir(parents=True, exist_ok=True)
head = json.loads(os.environ["AMD_CI_STATE_CHECKOUTS"])["head"]
dist = Path(head) / "studio/frontend/dist"
home = Path(os.environ["AMD_CI_WORK"]) / f"home_{a.state}"
backend = a.checkout / "studio/backend"
obs = {"dist": dist.is_dir()}

t = backend / "tests/test_idle_memory.py"
if t.is_file():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "tests/test_idle_memory.py"],
                       cwd=backend, capture_output=True, text=True, timeout=900)
    obs["pytest"] = r.stdout[-1500:]; obs["pytest_rc"] = r.returncode

port = {"base": 8911, "head": 8922}.get(a.state, 8933)
B = f"http://127.0.0.1:{port}"
env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(home), "HF_HOME": str(home / "hf"),
       "UNSLOTH_STUDIO_DEVICE_NAME": "my-computer"}
log = open(a.out.parent / f"studio_{a.state}.log", "wb")
srv = subprocess.Popen([sys.executable, "run.py", "--host", "127.0.0.1", "--port", str(port), "--frontend", str(dist)],
                       cwd=backend, env=env, stdout=log, stderr=subprocess.STDOUT)
def call(path, body=None, tok=None):
    req = urllib.request.Request(B + path, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    if tok: req.add_header("Authorization", "Bearer " + tok)
    return json.load(urllib.request.urlopen(req, timeout=60))

def server():
    # venv python.exe is a launcher; the real server is the child with the port open
    for c in psutil.net_connections("tcp"):
        if c.laddr and c.laddr.port == port and c.status == "LISTEN":
            return psutil.Process(c.pid)

PAGES = ["chat", "images", "video", "audio", "hub", "studio", "export", "library", "settings"]
try:
    for _ in range(180):
        try: urllib.request.urlopen(B + "/healthz", timeout=5); break
        except Exception: time.sleep(1)
    boot = next(home.rglob(".bootstrap_password")).read_text().strip()
    tok = call("/api/auth/login", {"username": "unsloth", "password": boot})["access_token"]
    new = secrets.token_hex(12)
    call("/api/auth/change-password", {"current_password": boot, "new_password": new}, tok)
    s = call("/api/auth/login", {"username": "unsloth", "password": new})
    seed = {"unsloth_auth_token": s["access_token"], "unsloth_auth_refresh_token": s.get("refresh_token", "")}
    p = server(); mb = lambda: round(p.memory_info().rss / 2**20)
    from playwright.sync_api import sync_playwright
    from shots_privacy import cover_screenshots
    cover_screenshots()
    with sync_playwright() as pw:
        b = pw.chromium.launch(); c = b.new_context(viewport={"width": 1440, "height": 900})
        c.add_init_script("const s=" + json.dumps(seed) + ";for(const k in s)if(!localStorage.getItem(k))localStorage.setItem(k,s[k]);")
        g = c.new_page(); errs = []; g.on("pageerror", lambda e: errs.append(str(e)[:200]))
        g.on("response", lambda r: errs.append(f"{r.status} {r.url[len(B):]}") if r.status >= 500 else None)
        def tour(tag):
            ms = {}
            for n in PAGES:
                t0 = time.time(); g.goto(f"{B}/{n}", wait_until="load")
                try: g.wait_for_function("document.querySelector('main') && document.querySelector('main').innerText.length > 20", timeout=30000)
                except Exception: errs.append(f"{tag} {n}: empty main")
                ms[n] = round((time.time() - t0) * 1000); time.sleep(4)
                (art / f"{tag}_{n}.txt").write_text(g.inner_text("body"), encoding="utf-8")
                g.screenshot(path=str(art / f"{tag}_{n}.png"), animations="disabled")
            return ms
        tour("0warm"); obs["ms_before"] = tour("1before")
        g.goto(f"{B}/images", wait_until="load"); time.sleep(3)
        obs["rss_busy"] = mb(); obs["trace"] = []
        for _ in range(18): time.sleep(10); obs["trace"].append(mb())
        obs["rss_rest"] = obs["trace"][-1]
        obs["ms_after"] = tour("2after"); obs["rss_after"] = mb(); obs["errors"] = errs
        b.close()
    obs["torch_loaded"] = any("torch" in Path(m.path).name.lower() for m in p.memory_maps())
except Exception as e:
    import traceback; traceback.print_exc(); obs["error"] = repr(e)
finally:
    a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    for q in ([*psutil.Process(srv.pid).children(recursive=True), psutil.Process(srv.pid)] if srv.poll() is None else []):
        try: q.kill()
        except Exception: pass
    log.close()
    txt = (a.out.parent / f"studio_{a.state}.log").read_text(errors="replace")
    obs["idle_lines"] = re.findall(r".*idle server:.*", txt)[:20]
    a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
