#!/usr/bin/env python3
"""Rebuild a confirmation-matrix llama.cpp tree from public GitHub sources only (stdlib + git), the way the unslothai nightly merges:
upstream ggml-org tag, then every pin of a pr-set file in order (git merge --no-ff, diff3; on conflict scripts/unsloth/additive_merge.py
from unslothai/llama.cpp master), then optional extra commits (cherry-pick). Prints the final tree hash: it must equal the hash in the
arm file (computed on the coordinator host from the same merges), else the tree is not the one measured there.

usage: python remote_tree.py ARMS.json ARM DEST_DIR
ARMS.json: {"tag": "b12966", "arms": {"P0": {"pins": [url...], "extra": [[repo_url, sha], ...], "tree": "<git tree sha>"}, ...}}
Pin urls look like https://github.com/<org>/llama.cpp/pull/<n>/commits/<sha>. Exit 0 = tree hash matches, 2 = mismatch, 1 = merge failed.
"""
import json, os, re, subprocess, sys, urllib.request

UP = "https://github.com/ggml-org/llama.cpp"
FORK = "https://github.com/unslothai/llama.cpp"


def git(*a, cwd=None, check=True):
    r = subprocess.run(["git", "-c", "user.name=cm", "-c", "user.email=cm@localhost", "-c", "merge.conflictStyle=diff3",
                        "-c", "core.autocrlf=false", "-c", "core.eol=lf", *a], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit("git %s failed: %s" % (" ".join(a), (r.stdout + r.stderr)[-1500:]))
    return r


def reconcile_op_count(dest):
    """What the nightly's resolve step does after the merge loop ("reconcile ggml op counts"): rewrite the
    static_assert(GGML_OP_COUNT == N) lines of ggml/src/ggml.c to the merged enum's count. (The nightly also bumps
    RPC_PROTO in ggml-rpc.h; RPC is not used by any cell, so that part is left out.) Returns (count, rewritten)."""
    h = open(os.path.join(dest, "ggml/include/ggml.h"), encoding="utf-8").read()
    body = h[h.index("enum ggml_op {"):]
    body = body[:re.search(r"^\s*GGML_OP_COUNT\s*,", body, re.M).start()]
    n = len(re.findall(r"^\s*GGML_OP_\w+\s*(?:=\s*\d+\s*)?,", body, re.M))
    p = os.path.join(dest, "ggml/src/ggml.c")
    c = open(p, encoding="utf-8").read()
    c2, k = re.subn(r'static_assert\(GGML_OP_COUNT == \d+, "GGML_OP_COUNT != \d+"\);',
                    'static_assert(GGML_OP_COUNT == %d, "GGML_OP_COUNT != %d");' % (n, n), c)
    if c2 != c:
        open(p, "w", encoding="utf-8", newline="\n").write(c2)
        git("commit", "-q", "-am", "cm: reconcile ggml op counts (%d)" % n, cwd=dest)
    return n, c2 != c


def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    arm = spec["arms"][sys.argv[2]]
    dest = os.path.abspath(sys.argv[3])
    tag = spec["tag"]
    if not os.path.isdir(os.path.join(dest, ".git")):
        git("init", "-q", dest)
    git("fetch", "-q", "--no-tags", UP, "refs/tags/%s:refs/tags/%s" % (tag, tag), cwd=dest)
    git("checkout", "-q", "-f", "--detach", tag, cwd=dest)
    git("clean", "-qfdx", cwd=dest)
    am = os.path.join(dest, ".cm_additive_merge.py")
    if not os.path.exists(am):
        with urllib.request.urlopen("https://raw.githubusercontent.com/unslothai/llama.cpp/master/scripts/unsloth/additive_merge.py") as r:
            src_am = r.read().decode("utf-8")
        # Windows: Path.write_text translates "\n" to "\r\n", which leaves CRLF files and refused pins; force LF.
        src_am = src_am.replace('errors="surrogateescape")\n', 'errors="surrogateescape", newline="")\n')
        open(am, "w", encoding="utf-8", newline="").write(src_am)
    by_src = {}
    for u in arm["pins"]:
        m = re.match(r"https://github\.com/([^/]+)/llama\.cpp/pull/(\d+)/commits/([0-9a-f]{40})", u)
        by_src.setdefault("https://github.com/%s/llama.cpp" % m.group(1), []).append(m.group(3))
    for src, shas in by_src.items():
        if git("fetch", "-q", "--no-tags", src, *shas, cwd=dest, check=False).returncode != 0:
            for s in shas:
                for s2 in (src, FORK, UP):
                    if git("fetch", "-q", "--no-tags", s2, s, cwd=dest, check=False).returncode == 0:
                        break
    for u in arm["pins"]:
        m = re.match(r".*/pull/(\d+)/commits/([0-9a-f]{40})", u)
        r = git("merge", "-q", "--no-ff", "--no-edit", "-m", "pin %s" % m.group(1), m.group(2), cwd=dest, check=False)
        if r.returncode == 0:
            continue
        env = dict(os.environ, GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_0="core.autocrlf", GIT_CONFIG_VALUE_0="false",
                   GIT_CONFIG_KEY_1="core.eol", GIT_CONFIG_VALUE_1="lf")
        ar = subprocess.run([sys.executable, am, "--repo", dest], cwd=dest, capture_output=True, text=True, env=env)
        left = git("diff", "--name-only", "--diff-filter=U", cwd=dest).stdout.split()
        if left:
            print((ar.stdout + ar.stderr)[-3000:])
            print("REFUSED pin %s: %s" % (m.group(1), left)); sys.exit(1)
        git("commit", "-q", "--no-edit", cwd=dest)
        print("pin %s: additive" % m.group(1))
    for src, sha in arm.get("extra", []):
        git("fetch", "-q", "--no-tags", src, sha, cwd=dest)
        if git("cherry-pick", "-x", sha, cwd=dest, check=False).returncode != 0:
            print("cherry-pick %s failed" % sha); sys.exit(1)
    os.remove(am)
    # the nightly's 'reconcile ggml op counts' phase (unsloth-prebuilt.yml), exactly as llama_pinset.sim_tag runs it:
    # scripts/unsloth/reconcile_op_count.py (+ its merge_checks.py import) from unslothai/llama.cpp master, then one commit
    rd = os.path.join(dest, ".cm_reconcile"); os.makedirs(rd, exist_ok=True)
    for f in ("reconcile_op_count.py", "merge_checks.py"):
        with urllib.request.urlopen("https://raw.githubusercontent.com/unslothai/llama.cpp/master/scripts/unsloth/" + f) as r:
            open(os.path.join(rd, f), "wb").write(r.read())
    ro = subprocess.run([sys.executable, os.path.join(rd, "reconcile_op_count.py"), "--root", dest, "--base-ref", "refs/tags/" + tag],
                        cwd=dest, capture_output=True, text=True)
    import shutil; shutil.rmtree(rd, ignore_errors=True)
    print("reconcile_op_count rc %d: %s" % (ro.returncode, " | ".join((ro.stdout + ro.stderr).strip().splitlines()[-2:])))
    if ro.returncode != 0:
        sys.exit(1)
    if git("diff", "--quiet", cwd=dest, check=False).returncode != 0:
        git("commit", "-qam", "Reconcile ggml op counts", cwd=dest)
    for p in arm.get("patches", []):   # git format-patch files next to ARMS.json (local-only commits)
        pp = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), p)
        if git("am", "-q", "--3way", pp, cwd=dest, check=False).returncode != 0:
            print("patch %s failed" % p); git("am", "--abort", cwd=dest, check=False); sys.exit(1)
    tree = git("rev-parse", "HEAD^{tree}", cwd=dest).stdout.strip()
    print("TREE %s expected %s %s" % (tree, arm.get("tree"), "MATCH" if tree == arm.get("tree") else "MISMATCH"))
    sys.exit(0 if tree == arm.get("tree") else 2)


if __name__ == "__main__":
    main()
