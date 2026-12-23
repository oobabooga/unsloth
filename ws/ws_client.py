"""Studio over HTTP, one server: load, one clip at a time."""
import json, os, subprocess, sys, threading, time
from pathlib import Path

import requests

import paths


def gpu_env(gpu):
    return dict(os.environ)


def mem_capped(args):
    return list(args)


def frozen(pid, dst):
    print("STUDIO_FROZEN", flush=True)


def studio_env(gpu):
    env = gpu_env(gpu)
    env["UNSLOTH_STUDIO_HOME"] = str(paths.STUDIO_HOME)
    return env


MINT = """
import sys
sys.path.insert(0, ".")
from auth import storage
raw, _ = storage.create_api_key(username = storage.DEFAULT_ADMIN_USERNAME, name = "benchmark")
print("KEY", raw)
"""


def free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p



def wait_http(url, timeout = 600, proc = None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            r = requests.get(url, timeout = 2)
            if r.status_code < 500:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"timeout waiting for {url}")



def kill_tree(p):
    import psutil
    try:
        procs = [psutil.Process(p.pid)] + psutil.Process(p.pid).children(recursive = True)
    except Exception:
        procs = []
    for q in procs:
        try:
            q.terminate()
        except Exception:
            pass
    _, alive = psutil.wait_procs(procs, timeout = 60)
    for q in alive:
        try:
            q.kill()
        except Exception:
            pass
    psutil.wait_procs(alive, timeout = 30)
    try:
        p.wait(timeout = 5)
    except Exception:
        pass



def studio_token(base, env):
    """An API key for the benchmark, minted once per Studio home with Studio's own auth storage, cached under
    <studio home>/benchmark_api_key."""
    cache = paths.STUDIO_HOME / "benchmark_api_key"
    if cache.exists():
        tok = cache.read_text().strip()
        if requests.get(base + "/api/inference/images/status", headers = {"Authorization": f"Bearer {tok}"}, timeout = 30).status_code != 401:
            return tok
    p = subprocess.run([str(paths.STUDIO_PY), "-c", MINT], cwd = paths.STUDIO_BACKEND, env = env, capture_output = True, text = True, timeout = 300)
    keys = [l.split(" ", 1)[1] for l in p.stdout.splitlines() if l.startswith("KEY ")]
    if not keys:
        raise RuntimeError(f"could not mint a Studio API key: {p.stderr[-2000:]}")
    cache.write_text(keys[0])
    cache.chmod(0o600)
    return keys[0]



def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in ("b64_json", "data_url")}
    if isinstance(x, list):
        return [_strip(v) for v in x[:4]]
    if isinstance(x, str) and len(x) > 500:
        return x[:200] + "..."
    return x



class Studio:
    def __init__(self, gpu, cfg, log, video = False):
        if not paths.STUDIO_PY.exists():
            raise RuntimeError(f"Studio venv not found at {paths.STUDIO_PY} (run setup/install_studio.sh)")
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        env = studio_env(gpu)
        env.update(cfg.get("env", {}))
        self.proc = subprocess.Popen(mem_capped([str(paths.STUDIO_PY), "run.py", "--host", "127.0.0.1", "--port", str(self.port), "--api-only"]),
                                     cwd = paths.STUDIO_BACKEND, env = env, stdout = log, stderr = subprocess.STDOUT,
                                     stdin = subprocess.DEVNULL)
        wait_http(self.base + "/api/health", proc = self.proc, timeout = 900)
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {studio_token(self.base, env)}"
        self.cfg = cfg
        self.video = video
        self.kind = "video" if video else "images"

    def load(self):
        t0 = time.time()
        r = self.s.post(self.base + f"/api/inference/{self.kind}/load", json = self.cfg["load"], timeout = 7200)
        if r.status_code != 200:
            raise RuntimeError(f"load failed {r.status_code}: {r.text[:3000]}")
        # the load runs on a background thread; poll until the status says loaded or the progress reports an error
        while True:
            time.sleep(0.25)
            st = self._status_get(f"/api/inference/{self.kind}/status")
            if st.get("loaded"):
                break
            pr = self._status_get(f"/api/inference/{self.kind}/load-progress")
            if pr.get("phase") == "error" or pr.get("error"):
                raise RuntimeError(f"load error: {json.dumps(pr)[:3000]}")
            if time.time() - t0 > 7200:
                raise RuntimeError("load timeout")
        return {"load_s": time.time() - t0, "status": st, "load_resp": r.json()}

    def _status_get(self, path, tries = 5):
        """GET a status path; a dropped or slow keep-alive (ConnectionError / Timeout) under memory pressure is retried
        on a fresh session with backoff. Only a real server exit (proc.poll() set) or 5 failed tries is a failure."""
        last = None
        i = 0
        t_first = time.time()
        while i < tries:
            if self.proc.poll() is not None:
                raise RuntimeError(f"studio server exited rc={self.proc.returncode} during load")
            try:
                return self.s.get(self.base + path, timeout = 60).json()
            except requests.exceptions.Timeout as e:
                # a live server that is slow to answer (one CPU, loader holding the GIL / a lock) is not a failure:
                # keep waiting on a fresh connection until the caller's load deadline; only an exit fails the cell
                last = e
                if time.time() - t_first > 3600:
                    raise RuntimeError(f"status poll: live server silent for an hour on {path}: {e!r}")
                self.status_retries = getattr(self, "status_retries", 0) + 1
                print(f"status poll slow ({self.status_retries}) on {path}: {e!r}"[:300], flush = True)
                h = dict(self.s.headers); self.s.close(); self.s = requests.Session(); self.s.headers.update(h)
                continue
            except requests.exceptions.ConnectionError as e:
                last = e
                self.status_retries = getattr(self, "status_retries", 0) + 1
                print(f"status poll retry {i + 1}/{tries} on {path}: {e!r}"[:300], flush = True)
                h = dict(self.s.headers); self.s.close(); self.s = requests.Session(); self.s.headers.update(h)
                time.sleep(min(8.0, 0.5 * 2 ** i))
                i += 1
        if self.proc.poll() is not None:
            raise RuntimeError(f"studio server exited rc={self.proc.returncode} during load")
        raise RuntimeError(f"status poll failed {tries} times, server still alive: {last!r}")

    def _poll(self, stop, rec):
        sess = requests.Session()
        sess.headers.update(self.s.headers)
        while not stop.is_set():
            try:
                p = sess.get(self.base + f"/api/inference/{self.kind}/generate-progress", timeout = 5).json()
                rec.append((time.time(), p.get("step", 0), p.get("total_steps", 0), p.get("phase"), p.get("active")))
            except Exception:
                pass
            time.sleep(0.05)

    def _post_when_ready(self, path, body, timeout):
        """POST a generate request; while Studio answers 409 "a model is loading" (it can report loaded while the
        load still finishes in the background, e.g. pinning encoder weights), wait and resubmit. Returns the response
        and the time of the accepted submission, which starts the render's timing."""
        t0 = time.time()
        while True:
            t = time.time()
            r = self.s.post(self.base + path, json = body, timeout = timeout)
            if r.status_code == 409 and "loading" in r.text and time.time() - t0 < 900:
                self.load_wait_s = round(time.time() - t0, 2)
                time.sleep(0.25)
                continue
            return r, t

    def run(self, body):
        rec = []
        stop = threading.Event()
        th = threading.Thread(target = self._poll, args = (stop, rec), daemon = True)
        th.start()
        t_submit = time.time()
        poll_errors = []
        if not self.video:
            r, t_submit = self._post_when_ready("/api/inference/images/generate", body, 7200)
            t_end = time.time()
            stop.set()
            th.join()
            if r.status_code != 200:
                raise RuntimeError(f"generate failed {r.status_code}: {r.text[:3000]}")
            resp = r.json()
        else:
            r, t_submit = self._post_when_ready("/api/inference/video/generate", body, 600)
            if r.status_code != 200:
                stop.set()
                raise RuntimeError(f"video generate failed {r.status_code}: {r.text[:3000]}")
            resp = r.json()
            seen_active = False
            while True:  # async job: wait until the progress endpoint reports it finished
                time.sleep(0.5)
                try:
                    p = self.s.get(self.base + "/api/inference/video/generate-progress", timeout = 30).json()
                except requests.exceptions.ConnectionError as e:  # a dropped keep-alive is not a failed render
                    poll_errors.append(repr(e)[:200])
                    if len(poll_errors) > 20:
                        raise
                    time.sleep(1)
                    continue
                except requests.exceptions.Timeout:
                    if self.proc.poll() is None:
                        frozen(self.proc.pid, paths.OUT / "logs" / f"stall_{int(time.time())}.txt")
                    raise
                seen_active = seen_active or bool(p.get("active"))
                if not p.get("active") and (p.get("video") or p.get("error") or seen_active):
                    resp = {"submit": resp, "final": p}
                    break
            t_end = time.time()
            stop.set()
            th.join()
            if resp["final"].get("error"):
                raise RuntimeError(f"video error: {resp['final'].get('error')}")
        out = {"t_submit": t_submit, "t_end": t_end, "total_s": t_end - t_submit}
        if getattr(self, "load_wait_s", None):
            out["load_wait_s"], self.load_wait_s = self.load_wait_s, None  # 409 "loading" time before the submit
        if poll_errors:
            out["poll_errors"] = poll_errors
        out["phases"], last = [], None  # every phase change, relative to the submit
        for (t, s, n, ph, a) in rec:
            if t >= t_submit and (ph, a) != last:
                out["phases"].append([round(t - t_submit, 3), ph, s, n, a])
                last = (ph, a)
        out["step_times"] = []
        for (t, s, n, ph, a) in rec:
            if t >= t_submit and s and ph in (None, "denoise") and (not out["step_times"] or out["step_times"][-1][1] != s):
                out["step_times"].append([round(t - t_submit, 3), s])
        # only live denoise records: a poll right after submit can still return the previous job's final state
        steps = [(t, s) for (t, s, n, ph, a) in rec if s and s > 0 and ph in (None, "denoise") and t >= t_submit]
        if steps:
            seen = {}
            for t, s in steps:
                seen.setdefault(s, t)
            ks = sorted(seen)
            out["first_step_t"], out["last_step_t"] = seen[ks[0]], seen[ks[-1]]
            if ks[-1] - ks[0] >= 2:
                out["s_per_step"] = (seen[ks[-1]] - seen[ks[0]]) / (ks[-1] - ks[0])
            out["pre_sampler_s"] = seen[ks[0]] - t_submit
            out["post_sampler_s"] = t_end - seen[ks[-1]]
        out["resp_meta"] = _strip(resp)
        return out

    def close(self):
        """The UI's own quit, so Studio can flush what it keeps for the next start; killed only if that hangs."""
        time.sleep(3)
        try:
            r = self.s.post(self.base + "/api/shutdown", timeout = 30)
            print("shutdown", r.status_code, flush = True)
            self.proc.wait(timeout = 90)
        except Exception as e:  # noqa: BLE001
            print("shutdown fell back to kill:", repr(e)[:200], flush = True)
        kill_tree(self.proc)


