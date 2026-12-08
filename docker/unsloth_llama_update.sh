#!/usr/bin/env bash
# Update the baked llama.cpp prebuilt in place, inside a running container,
# without pulling a new image. Downloads the newest portable llama.cpp bundle
# (the same target-pinned, sha256-verified bundle the image is built with) and
# atomically swaps it into $UNSLOTH_LLAMA_CPP_PATH, so the next GGUF export /
# model load uses it.
#
#   docker exec <container> unsloth-llama-update            # latest release
#   docker exec <container> unsloth-llama-update --tag b9773-mix-1f1aaa4
#   docker exec <container> unsloth-llama-update --check    # report only, no download
#   docker exec <container> unsloth-llama-update --if-newer # only a newer release, and only
#                                                           # over the image's own tree
#
# This reuses the build-time fetcher, which resolves the latest release via the
# GitHub /releases/latest redirect (no API token, not rate-limited) and installs
# the portable CUDA bundle that runs on CPU and every supported GPU. That makes
# it work the same in a CPU-only or a --gpus container, unlike the host-probing
# installer behind the in-app banner.
#
# Persistence: unmounted, the swap lands in the container's writable layer
# (survives docker restart). To keep it across a full recreate, mount the dir
# on a named volume (-v unsloth_llama:/opt/unsloth/llama.cpp); the updater
# detects the mount and swaps the bundle contents inside the volume.
set -euo pipefail

INSTALL_DIR="${UNSLOTH_LLAMA_CPP_PATH:-/opt/unsloth/llama.cpp}"
STUDIO_HOME="${UNSLOTH_STUDIO_HOME:-/opt/unsloth-studio}"
FETCHER="${UNSLOTH_LLAMA_FETCHER:-/usr/local/lib/unsloth/fetch_llama_prebuilt.py}"
REPO="unslothai/llama.cpp"
TAG="latest"
CHECK_ONLY=0
IF_NEWER=0
FRESH=0

# the header comment, up to the first line that is not one
usage() { awk 'NR > 1 && !/^#/ { exit } NR > 1 { print }' "$0"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --tag)          TAG="$2"; shift 2;;
        --install-dir)  INSTALL_DIR="$2"; shift 2;;
        --check)        CHECK_ONLY=1; shift;;
        --if-newer)     IF_NEWER=1; shift;;
        -h|--help)      usage; exit 0;;
        *) echo "unsloth-llama-update: unknown argument: $1" >&2; usage; exit 2;;
    esac
done

[ -f "$FETCHER" ] || { echo "unsloth-llama-update: fetcher not found at $FETCHER" >&2; exit 1; }

# the fetcher is stdlib-only, so any python works
PY=""
for cand in \
    "$STUDIO_HOME/unsloth_studio/bin/python" \
    /opt/unsloth-venv/bin/python \
    python3 python; do
    command -v "$cand" >/dev/null 2>&1 && { PY="$cand"; break; }
    [ -x "$cand" ] && { PY="$cand"; break; }
done
[ -n "$PY" ] || { echo "unsloth-llama-update: no python found" >&2; exit 1; }

# amd64 -> linux-x64-cuda12 portable; arm64 -> linux-arm64-cuda13 portable.
case "$(uname -m)" in
    x86_64|amd64) ARCH="amd64";;
    aarch64|arm64) ARCH="arm64";;
    *) echo "unsloth-llama-update: unsupported arch $(uname -m)" >&2; exit 1;;
esac

# Compare the full "release_tag"; the marker's "tag" is the normalized base build.
installed_tag() {
    "$PY" - "$INSTALL_DIR" <<'PY' 2>/dev/null || echo "unknown"
import json, os, sys
p = os.path.join(sys.argv[1], "UNSLOTH_PREBUILT_INFO.json")
try:
    d = json.load(open(p)); print(d.get("release_tag") or d.get("tag") or d.get("upstream_tag") or "unknown")
except Exception:
    print("unknown")
PY
}

resolve_latest() {
    "$PY" - "$FETCHER" "$REPO" <<'PY' 2>/dev/null || echo ""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("flp", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print(m.resolve_latest_tag(sys.argv[2]))
PY
}

# -L too: a dangling symlink still occupies the path
present() { [ -e "$1" ] || [ -L "$1" ]; }

if [ "$CHECK_ONLY" = "1" ]; then
    CUR="$(installed_tag)"
    echo "[llama-update] install dir: $INSTALL_DIR"
    echo "[llama-update] installed:   $CUR"
    LATEST="$(resolve_latest)"
    echo "[llama-update] latest:      ${LATEST:-unknown}"
    # resolve_latest swallows every failure into "", so an empty value means the
    # lookup never happened; "up to date" would report a state it could not observe
    if [ -z "$LATEST" ]; then
        echo "[llama-update] could not reach the release feed; update status UNKNOWN" >&2
        echo "[llama-update] (retry once the container has network access)" >&2
        exit 1
    fi
    if [ "$LATEST" != "$CUR" ]; then
        echo "[llama-update] an update is available (run without --check to apply)"
    else
        echo "[llama-update] up to date"
    fi
    exit 0
fi

# a sibling temp dir is on the same filesystem, so the swap is an atomic rename
parent="$(dirname "$INSTALL_DIR")"

# A named volume mounted AT the install dir cannot be renamed (EBUSY), so swap its
# CONTENTS instead. UNSLOTH_LLAMA_UPDATE_IN_PLACE=1/0 overrides autodetection.
IN_PLACE="${UNSLOTH_LLAMA_UPDATE_IN_PLACE:-}"
if [ -z "$IN_PLACE" ]; then
    IN_PLACE=0
    if command -v mountpoint >/dev/null 2>&1 && mountpoint -q "$INSTALL_DIR" 2>/dev/null; then
        IN_PLACE=1
    elif present "$INSTALL_DIR" && [ "$(stat -c %d "$INSTALL_DIR" 2>/dev/null)" != "$(stat -c %d "$parent" 2>/dev/null)" ]; then
        IN_PLACE=1   # filesystem boundary = a volume, on hosts without mountpoint(1)
    fi
fi

# One writer at a time, from recovery through the swap: unsloth-studio-update runs this
# too, and two runs would each put their own release over the other's. Held on an open
# fd, so the kernel drops it however the run ends. A volume can be shared by several
# containers, which share nothing beside the mount point, so its lock is inside it; the
# swap never moves that file.
if [ "$IN_PLACE" = "1" ]; then
    LOCK="$INSTALL_DIR/.unsloth-llama-update.lock"
else
    LOCK="${INSTALL_DIR}.update.lock"
fi
command -v flock >/dev/null 2>&1 || { echo "unsloth-llama-update: flock (util-linux) is missing; refusing to run unlocked." >&2; exit 1; }
exec 8>>"$LOCK" || { echo "unsloth-llama-update: cannot open $LOCK" >&2; exit 1; }
if ! flock -n 8; then
    echo "unsloth-llama-update: another unsloth-llama-update is running (holding $LOCK); wait for it to finish, then retry. Nothing was changed." >&2
    exit 1
fi

# Puts an in-volume backup ($1) back. Once the drain finished (its sentinel), every other
# top-level entry is the new release, half moved in, and goes: the loop below only sees
# the old tree's names, and ggml dlopens every libggml-*.so. Before that, a same-named
# top-level entry can only be a half-moved new one.
restore_in_place() {
    local bk="$1" fail=0 e
    if [ -e "$bk/.unsloth-drained" ]; then
        find "$INSTALL_DIR" -mindepth 1 -maxdepth 1 ! -path "$bk" ! -path "$LOCK" \
             -exec rm -rf {} + 2>/dev/null || true
        rm -f "$bk/.unsloth-drained"
    fi
    for e in "$bk"/* "$bk"/.[!.]* "$bk"/..?*; do
        present "$e" || continue
        if present "$INSTALL_DIR/$(basename "$e")"; then
            rm -rf "${INSTALL_DIR:?}/$(basename "$e")" 2>/dev/null || true
        fi
        mv "$e" "$INSTALL_DIR/" 2>/dev/null || fail=1
    done
    if [ "$fail" = "0" ]; then
        rmdir "$bk" 2>/dev/null || true
        return 0
    fi
    echo "[llama-update] CRITICAL: restore failed; previous install preserved at $bk" >&2
    return 1
}

# What a SIGKILL left, put right before anything reads the installed release or can exit.
# A committed run renames its backup to .gone.* before deleting it, so a .gone.* is
# scratch and an .old.* is a previous install the swap never finished replacing. Under
# the lock, any work dir is a dead run's.
if [ "$IN_PLACE" = "1" ]; then
    rm -rf "$INSTALL_DIR"/.gone.* "$INSTALL_DIR"/.llamaupd.*
    stranded="$(ls -1dt -- "$INSTALL_DIR"/.old.* 2>/dev/null | head -n 1 || true)"
    if [ -n "$stranded" ]; then
        echo "[llama-update] restoring the install an interrupted update left at $stranded"
        restore_in_place "$stranded" || exit 1
    fi
else
    rm -rf "$INSTALL_DIR".gone.* "$parent"/.llamaupd.*
    if ! present "$INSTALL_DIR"; then
        stranded="$(ls -1dt -- "$INSTALL_DIR".old.* 2>/dev/null | head -n 1 || true)"
        if [ -n "$stranded" ]; then
            echo "[llama-update] restoring the install an interrupted update left at $stranded"
            mv -T "$stranded" "$INSTALL_DIR"
        fi
    fi
fi
# Nothing there (an empty volume holds only the lock) is a fresh install, which becomes
# the image's own tree.
if ! present "$INSTALL_DIR" \
    || [ -z "$(find "$INSTALL_DIR" -mindepth 1 -maxdepth 1 ! -path "$LOCK" -print -quit 2>/dev/null)" ]; then
    echo "[llama-update] no llama.cpp at $INSTALL_DIR; installing it"
    FRESH=1
fi

CUR="$(installed_tag)"
echo "[llama-update] install dir: $INSTALL_DIR"
echo "[llama-update] installed:   $CUR"

# --if-newer (what unsloth-studio-update runs) changes only the image's own tree, and only
# for a release llama_cpp_freshness.is_behind would also offer: a lower base build or a
# bare bNNNN over a mix of the same base is not newer. The tag is pinned to what was
# compared, so the install cannot move to a release published since.
if [ "$IF_NEWER" = "1" ]; then
    if [ "$FRESH" != "1" ] && [ ! -e "$INSTALL_DIR/.unsloth-studio-owned" ]; then
        echo "[llama-update] $INSTALL_DIR was not installed by this image (no .unsloth-studio-owned); left as it is"
        echo "[llama-update] (update that build yourself, or run unsloth-llama-update to replace it)"
        exit 0
    fi
    WANT="$TAG"
    [ "$WANT" = "latest" ] && WANT="$(resolve_latest)"
    if [ -z "$WANT" ]; then
        echo "[llama-update] could not reach the release feed; llama.cpp was left as it is" >&2
        exit 1
    fi
    if [ "$WANT" = "$CUR" ]; then
        echo "[llama-update] up to date ($CUR)"
        exit 0
    fi
    # bNNNN of a release tag (b9773-mix-1f1aaa4 -> 9773), empty for anything else
    build_of() { case "$1" in b[0-9]*) _n="${1#b}"; echo "${_n%%[!0-9]*}";; esac; }
    _want_build="$(build_of "$WANT")"
    _cur_build="$(build_of "$CUR")"
    if [ -n "$_want_build" ] && [ -n "$_cur_build" ]; then
        if [ "$_want_build" -lt "$_cur_build" ]; then
            echo "[llama-update] the installed $CUR is newer than $WANT; left as it is"
            exit 0
        fi
        if [ "$_want_build" = "$_cur_build" ] && [ "$WANT" = "b$_want_build" ]; then
            echo "[llama-update] the installed $CUR carries patches the bare $WANT lacks; left as it is"
            exit 0
        fi
    fi
    echo "[llama-update] newer release: $WANT"
    TAG="$WANT"
fi

if [ "$IN_PLACE" = "1" ]; then
    # work + backup live UNDER the install dir, so every swap step is a same-fs rename
    work="$(mktemp -d "$INSTALL_DIR/.llamaupd.XXXXXX")"
    backup="$INSTALL_DIR/.old.$$"
    gone="$INSTALL_DIR/.gone.$$"
else
    work="$(mktemp -d "$parent/.llamaupd.XXXXXX")"
    backup="${INSTALL_DIR}.old.$$"
    gone="${INSTALL_DIR}.gone.$$"
fi
swap_done=0
# The exit handler must never delete $backup while it is the ONLY copy: restore
# first, remove only once the new tree is active.
cleanup() {
    if [ "$swap_done" -ne 1 ]; then
        if [ "$IN_PLACE" = "1" ]; then
            # the work dir goes with the half-moved release; it is removed below anyway
            [ -d "$backup" ] && { restore_in_place "$backup" || true; }
        elif ! present "$INSTALL_DIR" && present "$backup"; then
            if ! mv "$backup" "$INSTALL_DIR" 2>/dev/null; then
                echo "[llama-update] CRITICAL: restore failed; previous install preserved at $backup" >&2
            fi
        fi
    fi
    rm -rf "$work" 2>/dev/null || true
    if [ "$swap_done" = "1" ]; then
        rm -rf "$backup" "$gone" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
new="$work/llama.cpp"

echo "[llama-update] fetching llama.cpp '$TAG' ($ARCH portable) ..."
"$PY" "$FETCHER" "$TAG" "$ARCH" "$new"

# keep the Studio ownership marker so setup.sh and --if-newer keep recognising the dir;
# a tree this run installs where there was none is the image's own too
if [ "$FRESH" = "1" ] || [ -e "$INSTALL_DIR/.unsloth-studio-owned" ]; then
    touch "$new/.unsloth-studio-owned"
fi

echo "[llama-update] swapping into place ..."
if [ "$IN_PLACE" = "1" ]; then
    mkdir "$backup"
    find "$INSTALL_DIR" -mindepth 1 -maxdepth 1 \
         ! -path "$work" ! -path "$backup" ! -path "$LOCK" -exec mv -t "$backup" {} +
    # every old entry is now in $backup, so from here a restore may clear the install
    # dir first; on disk, so a run after a SIGKILL knows it too. set -e means a failed
    # drain never reaches this
    : > "$backup/.unsloth-drained"
    if find "$new" -mindepth 1 -maxdepth 1 -exec mv -t "$INSTALL_DIR" {} +; then
        swap_done=1
        # renamed before it is deleted: a kill during the delete must not leave an .old.*
        # that a later run would put back over the new release
        mv -T "$backup" "$gone" 2>/dev/null || true
    else
        echo "[llama-update] swap failed; restoring previous install" >&2
        exit 1
    fi
else
    ! present "$INSTALL_DIR" || mv "$INSTALL_DIR" "$backup"
    if mv "$new" "$INSTALL_DIR"; then
        swap_done=1
        ! present "$backup" || mv -T "$backup" "$gone" 2>/dev/null || true
    else
        echo "[llama-update] swap failed; restoring previous install" >&2
        ! present "$backup" || mv "$backup" "$INSTALL_DIR"
        exit 1
    fi
fi

echo "[llama-update] installed now: $(installed_tag)"
echo "[llama-update] done (reload your model / re-run export to use it)"
