# SPDX-License-Identifier: AGPL-3.0-only
"""rootfs.py IMAGE:TAG DIR : libraries of a public Docker Hub base image, unpacked without root rights"""
import io, json, os, subprocess, sys, urllib.request as U
r, t = sys.argv[1].split(":"); d = sys.argv[2]; os.makedirs(d, exist_ok=True); R = "https://registry-1.docker.io/v2/%s/" % r; X = "application/vnd.oci.image.%s.v1+json, application/vnd.docker.distribution.manifest.%sv2+json"
K = json.load(U.urlopen("https://auth.docker.io/token?service=registry.docker.io&scope=repository:%s:pull" % r))["token"]
class NoAuth(U.HTTPRedirectHandler):
    def redirect_request(self, *a): q = super().redirect_request(*a); q.remove_header("Authorization"); return q
def get(p, a="*/*"): return U.build_opener(NoAuth).open(U.Request(R + p, headers={"Authorization": "Bearer " + K, "Accept": a}), timeout=300).read()
j = json.loads(get("manifests/" + t, X % ("index", "list.")))
if "manifests" in j: j = json.loads(get("manifests/" + next(m["digest"] for m in j["manifests"] if m["platform"]["architecture"] == "amd64"), X % ("manifest", "")))
for l in j["layers"]:
    b = get("blobs/" + l["digest"]); z = "--zstd" if b[:4] == b"\x28\xb5\x2f\xfd" else "-z"
    subprocess.run(["tar", "x", z, "-C", d, "--no-same-owner", "--no-same-permissions", "--exclude=dev/*", "--exclude=./dev/*", "--exclude=usr/share/*", "--exclude=./usr/share/*", "--exclude=var/*", "--exclude=./var/*"], input=b, stderr=subprocess.DEVNULL)
