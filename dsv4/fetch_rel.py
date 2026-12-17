"""Wait for a new unslothai/llama.cpp prebuilt release (created after --after) that carries the Windows x64 Vulkan zip,
then download it (anonymous), unzip it flat into --dest and write --dest.ready (JSON: tag, asset, size, sha256).
Polls the public releases API every --every seconds for at most --max-min minutes."""
import argparse, hashlib, io, json, sys, time, urllib.request, zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--after", required=True)
ap.add_argument("--suffix", default="-windows-x64-vulkan.zip")
ap.add_argument("--dest", required=True)
ap.add_argument("--every", type=int, default=240)
ap.add_argument("--max-min", type=float, default=200)
ap.add_argument("--tag", default="")
ap.add_argument("--raw-json", default="", help="poll this URL for {zip_url, sha256, ...}; download zip_url, verify sha256, unzip")
ap.add_argument("--exclude", default="b13171-mix-b01aa90,b13171-mix-fb9792b")
A = ap.parse_args()
dest = Path(A.dest); ready = Path(str(dest) + ".ready")


def get(url, raw=False):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "dsv4-ci"})
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read()
    return b if raw else json.loads(b)


t0 = time.time()
while A.raw_json and time.time() - t0 < A.max_min * 60:
    try:
        meta = get(A.raw_json + "?t=%d" % time.time())
        b = get(meta["zip_url"], raw=True)
        sha = hashlib.sha256(b).hexdigest()
        if sha != meta["sha256"]:
            print("sha mismatch (stale raw cache?)", sha, meta["sha256"], flush=True)
        else:
            dest.mkdir(parents=True, exist_ok=True)
            zipfile.ZipFile(io.BytesIO(b)).extractall(dest)
            meta.update({"size": len(b), "sha256_verified": sha, "via": "raw", "files": len(list(dest.iterdir())), "waited_s": round(time.time() - t0)})
            ready.write_text(json.dumps(meta), encoding="utf-8")
            print("READY", ready.read_text(encoding="utf-8"), flush=True)
            sys.exit(0)
    except Exception as e:  # noqa: BLE001
        print(time.strftime("%H:%M:%S"), "raw not ready:", repr(e)[:200], flush=True)
    time.sleep(A.every)
if A.raw_json:
    print("TIMEOUT", flush=True); sys.exit(1)
while time.time() - t0 < A.max_min * 60:
    try:
        rels = get("https://api.github.com/repos/unslothai/llama.cpp/releases?per_page=15")
        cands = [r for r in rels if (r.get("tag_name") == A.tag if A.tag else (r.get("created_at") or "") >= A.after) and not r.get("draft")]
        cands.sort(key=lambda r: r.get("created_at") or "", reverse=True)
        for r in cands:
            assets = [a for a in r.get("assets", []) if a["name"].startswith("app-") and a["name"].endswith(A.suffix) and a.get("state", "uploaded") == "uploaded"]
            if not assets:
                continue
            a = assets[0]
            print("found", r["tag_name"], r.get("created_at"), a["name"], a["size"], flush=True)
            b = get(a["browser_download_url"], raw=True)
            sha = hashlib.sha256(b).hexdigest()
            if len(b) != a["size"] or (a.get("digest") and a["digest"] != "sha256:" + sha):
                print("size/digest mismatch", len(b), a["size"], a.get("digest"), sha, flush=True); continue
            dest.mkdir(parents=True, exist_ok=True)
            zipfile.ZipFile(io.BytesIO(b)).extractall(dest)
            srcs = [x["name"] for x in r.get("assets", []) if x["name"].startswith("llama.cpp-source-commit-")]
            ready.write_text(json.dumps({"tag": r["tag_name"], "created_at": r.get("created_at"), "asset": a["name"], "size": len(b), "sha256": sha,
                                         "source_commit_asset": srcs, "body": (r.get("body") or "")[:6000], "files": len(list(dest.iterdir())), "waited_s": round(time.time() - t0)}), encoding="utf-8")
            print("READY", ready.read_text(encoding="utf-8"), flush=True)
            sys.exit(0)
        print(time.strftime("%H:%M:%S"), "no matching release yet:", [r.get("tag_name") for r in cands], flush=True)
    except Exception as e:  # noqa: BLE001
        print("poll error", repr(e)[:300], flush=True)
        try:  # API refused (anonymous rate limit): the web redirect of releases/latest is not rate-limited the same way
            req = urllib.request.Request("https://github.com/unslothai/llama.cpp/releases/latest", headers={"User-Agent": "dsv4-ci"})
            with urllib.request.urlopen(req, timeout=60) as r:
                tag = r.geturl().rstrip("/").rsplit("/", 1)[-1]
            print("latest via web:", tag, flush=True)
            if (A.tag and tag == A.tag) or (not A.tag and tag not in A.exclude.split(",") and "-mix-" in tag):
                name = "app-%s%s" % (tag, A.suffix)
                b = get("https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (tag, name), raw=True)
                sha = hashlib.sha256(b).hexdigest()
                dest.mkdir(parents=True, exist_ok=True)
                zipfile.ZipFile(io.BytesIO(b)).extractall(dest)
                ready.write_text(json.dumps({"tag": tag, "asset": name, "size": len(b), "sha256": sha, "via": "web-latest",
                                             "files": len(list(dest.iterdir())), "waited_s": round(time.time() - t0)}), encoding="utf-8")
                print("READY", ready.read_text(encoding="utf-8"), flush=True)
                sys.exit(0)
        except Exception as e2:  # noqa: BLE001
            print("web fallback error", repr(e2)[:300], flush=True)
    time.sleep(A.every)
print("TIMEOUT", flush=True)
sys.exit(1)
