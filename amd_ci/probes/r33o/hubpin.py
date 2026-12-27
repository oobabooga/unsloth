"""One commit per repo, big files from the runner's own mirror. A small server on this machine: every Hub question is answered by huggingface.co
itself (so "main" is one commit), and only the address of a file over 8 MB is replaced by the mirror's, after the mirror has shown the same etag
(sha256) and size. No mirror, or a mirror without that file: huggingface.co's own address stays.
In a script:   import hubpin; url = hubpin.start(); os.environ["HF_ENDPOINT"] = url      (keep the process alive while files are fetched)
By hand:       python hubpin.py fetch REPO [--allow PATTERN ...] [--limit-min 40]        (into HF_HOME; writes refs/main; checks each sha256)
The mirror is what HF_ENDPOINT holds when this module is imported (or HUBPIN_MIRROR)."""
import argparse, glob, hashlib, http.client, json, os, re, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HUB = "https://huggingface.co"
MIRROR = (os.environ.get("HUBPIN_MIRROR") or os.environ.get("HF_ENDPOINT") or HUB).rstrip("/")
BIG = 8 << 20
FILE = re.compile(r"^/((?:datasets/|spaces/)?[^/]+/[^/]+)/resolve/([^/]+)/([^?]+)")
LOG, _known, _lock = [], {}, threading.Lock()


def say(m):
    LOG.append(m)
    print("HUBPIN " + m, flush = True)


def ask(method, url, headers = None, body = None, timeout = 60):
    u = urllib.parse.urlsplit(url)
    c = (http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection)(u.netloc, timeout = timeout)
    c.request(method, (u.path or "/") + ("?" + u.query if u.query else ""), body = body, headers = headers or {})
    return c, c.getresponse()


def _tag(r):
    return (r.getheader("X-Linked-Etag") or r.getheader("ETag") or "").replace("W/", "").strip('"')


def _size(r):
    v = r.getheader("X-Linked-Size") or r.getheader("Content-Length")
    return int(v) if v and v.isdigit() else None


def on_mirror(repo, commit, name, tag, size):
    """The mirror's address of exactly this file, or None."""
    if MIRROR == HUB:
        return None
    with _lock:
        if (repo, name, tag) in _known:
            return _known[(repo, name, tag)]
    got, why = None, []
    for rev in (commit, "main"):
        url = f"{MIRROR}/{repo}/resolve/{rev}/{name}"
        try:
            for _ in range(4):      # its own relative redirects
                c, r = ask("HEAD", url, {"User-Agent": "hubpin", "Accept-Encoding": "identity"})
                r.read(); c.close(); loc = r.getheader("Location")
                if r.status in (301, 302, 303, 307, 308) and loc and not _tag(r) :
                    url = urllib.parse.urljoin(url, loc); continue
                break
            if r.status < 400 and tag and _tag(r) == tag and _size(r) in (size, None, 0):
                got = f"{MIRROR}/{repo}/resolve/{rev}/{name}"; break
            why.append(f"{rev[:8]}: {r.status} etag {_tag(r)[:12]} size {_size(r)}")
        except Exception as exc:  # noqa: BLE001 - then the Hub's own address stays
            why.append(f"{rev[:8]}: {exc!r}"[:160])
    say(f"{repo}/{name} {(size or 0) / 2**30:.2f} GiB {commit[:8]}: " + ("mirror" if got else "NOT on the mirror, from the Hub itself (" + "; ".join(why) + ")"))
    with _lock:
        _known[(repo, name, tag)] = got
    return got


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def go(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        hd = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection", "accept-encoding", "authorization", "content-length")}
        hd["Accept-Encoding"] = "identity"
        try:
            for i in range(4):
                try:
                    c, r = ask(self.command, HUB + self.path, hd, body)
                    if r.status not in (429, 500, 502, 503, 504) or i == 3:
                        break
                    r.read(); c.close()
                except OSError:
                    if i == 3:
                        raise
                time.sleep(2 * 2**i)
            m, loc, new = FILE.match(self.path), r.getheader("Location"), None
            if m and r.status in (200, 302, 307) and (_size(r) or 0) > BIG and (r.getheader("X-Repo-Commit") or "") and not (loc or "").startswith("/"):
                new = on_mirror(m[1], r.getheader("X-Repo-Commit"), urllib.parse.unquote(m[3]) if "%" not in m[3] else m[3], _tag(r), _size(r))
            self.send_response(r.status if not (new and r.status == 200) else 302)
            for k, v in r.getheaders():
                if k.lower() in ("transfer-encoding", "connection", "content-length", "location", "link") or k.lower().startswith("x-xet"):
                    continue
                self.send_header(k, v)
            if new or loc:
                self.send_header("Location", new or loc.replace(HUB + "/", "/"))
            if self.command == "HEAD" or r.status in (204, 304):
                self.send_header("Content-Length", r.getheader("Content-Length") or "0"); self.end_headers(); r.read()
            elif new:
                self.send_header("Content-Length", "0"); self.end_headers()
            else:
                # chunks, so a large file from the Hub itself does not have to fit into the memory
                self.send_header("Connection", "close"); self.end_headers(); self.close_connection = True
                while (b := r.read(1 << 20)):
                    self.wfile.write(b)
            c.close()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:  # noqa: BLE001 - the client sees an ordinary failed request
            say(f"{self.command} {self.path[:120]}: {exc!r}"[:300])
            try:
                self.send_error(502)
            except OSError:
                pass
            self.close_connection = True
    do_GET = do_HEAD = do_POST = go


def start():
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.daemon_threads = True
    threading.Thread(target = s.serve_forever, daemon = True).start()
    url = f"http://127.0.0.1:{s.server_address[1]}"
    say(f"{url}: questions {HUB}, files over 8 MB " + ("from the mirror" if MIRROR != HUB else "from the Hub itself (no mirror set)"))
    return url


def hub_dir():
    return os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")


def cache_state():
    """{repo: {"gib", "snapshots", "partials"}} of the Hub cache; more than one snapshot = more than one commit."""
    out = {}
    for d in glob.glob(os.path.join(hub_dir(), "models--*")):
        b = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs]
        real = [f for f in b if not os.path.islink(f)]
        out[os.path.basename(d)[8:].replace("--", "/")] = {"bytes": sum(os.path.getsize(f) for f in real if os.path.exists(f)), "snapshots": sorted(x[:8] for x in (os.listdir(os.path.join(d, "snapshots")) if os.path.isdir(os.path.join(d, "snapshots")) else [])),
                                                                 "partials": sum(f.endswith(".incomplete") for f in b)}
    return out


def xet_facts():
    """Why a download on this machine takes HTTP instead of Xet: the switches in the environment, and what the two Xet hosts answer."""
    out = {"env": {k: os.environ[k] for k in ("HF_HUB_DISABLE_XET", "UNSLOTH_DISABLE_XET", "UNSLOTH_STABLE_DOWNLOADS", "HF_HUB_ENABLE_HF_TRANSFER") if k in os.environ}}
    for name, base in (("hub", HUB), ("mirror", MIRROR)):
        if name == "mirror" and MIRROR == HUB:
            continue
        try:
            c, r = ask("GET", base + "/api/models/unsloth/Qwen3-30B-A3B-Instruct-2507/xet-read-token/main", {"User-Agent": "hubpin"}, timeout = 10)
            b = r.read(65536); c.close(); out[name + "_token"] = r.status
            cas = (json.loads(b) if r.status == 200 else {}).get("casUrl")
            if cas:
                try:
                    c, r = ask("HEAD", cas, {"User-Agent": "hubpin"}, timeout = 10); r.read(); c.close(); out[name + "_cas"] = r.status
                except Exception as exc:  # noqa: BLE001
                    out[name + "_cas"] = type(exc).__name__
        except Exception as exc:  # noqa: BLE001
            out[name + "_token"] = type(exc).__name__
    return out


def check_sha(since):
    """Every large file that came into the cache after `since` against its name (the Hub names it by its sha256): (checked, [bad])."""
    n, bad = 0, []
    for f in glob.glob(os.path.join(hub_dir(), "models--*", "blobs", "*")):
        if re.fullmatch(r"[0-9a-f]{64}", os.path.basename(f)) and os.path.getmtime(f) >= since:
            h = hashlib.sha256()
            with open(f, "rb") as g:
                while (b := g.read(8 << 20)):
                    h.update(b)
            n += 1
            if h.hexdigest() != os.path.basename(f):
                bad.append(f)
    return n, bad


def main():
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices = ["fetch"]); ap.add_argument("repo", nargs = "+"); ap.add_argument("--allow", nargs = "*"); ap.add_argument("--limit-min", type = float, default = 40)
    a = ap.parse_args(); t0 = time.time() - 2
    threading.Timer(a.limit_min * 60, lambda: (say(f"LIMIT: {a.limit_min} min are over, stopped; {json.dumps(cache_state())}"), os._exit(4))).start()
    os.environ.update(HF_ENDPOINT = start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1")
    from huggingface_hub import snapshot_download
    for repo in a.repo:
        t = time.time(); p = snapshot_download(repo, allow_patterns = a.allow or None, token = False, max_workers = 4)
        say(f"{repo} -> {p} in {time.time() - t:.0f} s")
    n, bad = check_sha(t0)
    say(f"sha256 checked: {n}, wrong: {bad}; {json.dumps({k: v for k, v in cache_state().items() if k in a.repo})}")
    sys.stdout.flush(); os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
