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

# A trailing slash would spell the install dir's own entries differently from the names
# compared against them.
while [ "${#INSTALL_DIR}" -gt 1 ] && [ "${INSTALL_DIR%/}" != "$INSTALL_DIR" ]; do
    INSTALL_DIR="${INSTALL_DIR%/}"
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

# --if-newer never replaces a link (a user's own build, usually) and writes nothing
# through it, not even the lock, so this comes first.
if [ "$IF_NEWER" = "1" ] && [ -L "$INSTALL_DIR" ]; then
    echo "[llama-update] $INSTALL_DIR is a link to $(readlink -- "$INSTALL_DIR"); left as it is"
    echo "[llama-update] (update that build yourself, or run unsloth-llama-update to replace the link)"
    exit 0
fi

# a sibling temp dir is on the same filesystem, so the swap is an atomic rename
parent="$(dirname "$INSTALL_DIR")"
base="$(basename "$INSTALL_DIR")"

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

# Every directory this helper creates carries an identity file, removed last, and recovery
# and cleanup act on nothing without one: a name alone (a user's .old.local, an older
# helper's half-deleted backup) proves nothing about what a directory holds.
BACKUP_ID=".unsloth-llama-update-backup"
WORK_ID=".unsloth-llama-update-work"
DRAINED=".unsloth-drained"       # in a backup: every old entry has been moved into it
COMMITTED=".unsloth-committed"   # in a backup: the new release is in place, discard it
LOCK_NAME=".unsloth-llama-update.lock"

# One writer at a time, from recovery through the swap: unsloth-studio-update runs this
# too, and two runs would each put their own release over the other's. Held on an open
# fd, so the kernel drops it however the run ends. A volume can be shared by several
# containers, which share nothing beside the mount point, so its lock is inside it; the
# swap never moves that file.
if [ "$IN_PLACE" = "1" ]; then
    LOCK="$INSTALL_DIR/$LOCK_NAME"
else
    LOCK="${INSTALL_DIR}.update.lock"
fi
command -v flock >/dev/null 2>&1 || { echo "unsloth-llama-update: flock (util-linux) is missing; refusing to run unlocked." >&2; exit 1; }
exec 8>>"$LOCK" || { echo "unsloth-llama-update: cannot open $LOCK" >&2; exit 1; }
if ! flock -n 8; then
    echo "unsloth-llama-update: another unsloth-llama-update is running (holding $LOCK); wait for it to finish, then retry. Nothing was changed." >&2
    exit 1
fi

# The top-level names in $1. Callers compare them as plain strings: find -path would read
# them as globs, and a path spelled differently (a trailing slash) would not match.
entries() {
    local e
    for e in "$1"/* "$1"/.[!.]* "$1"/..?*; do
        if present "$e"; then printf '%s\n' "${e##*/}"; fi
    done
    return 0
}
ours() { [ -d "$1" ] && [ ! -L "$1" ] && [ -e "$1/$2" ]; }
# Deletes a directory this helper made ($1, identity $2). The markers go last, the
# identity file very last, so a kill part-way leaves it recognisable to the next run.
remove_ours() {
    local name
    ours "$1" "$2" || return 0
    while IFS= read -r name; do
        case "$name" in "$2"|"$COMMITTED") continue;; esac
        rm -rf -- "${1:?}/$name"
    done < <(entries "$1")
    rm -f -- "$1/$COMMITTED" "$1/$DRAINED"
    rm -f -- "$1/$2"
    rmdir -- "$1" 2>/dev/null || true
}
# A name in $1 that nothing there uses yet: $2 plus this run's pid, or the next number.
fresh_name() {
    local n=$$
    while present "$1/$2$n"; do n=$((n + 1)); done
    printf '%s\n' "$1/$2$n"
}

# Puts this helper's in-volume backup ($1) back. Once its drain finished, the other
# top-level entries are the new release, half moved in, and go: ggml dlopens every
# libggml-*.so, so a file only the new release has must not stay. Any other .old.* is
# not this backup and is never touched.
restore_in_place() {
    local bk="$1" name fail=0
    if [ -e "$bk/$DRAINED" ]; then
        while IFS= read -r name; do
            case "$name" in "${bk##*/}"|"$LOCK_NAME"|.old.*) continue;; esac
            rm -rf -- "${INSTALL_DIR:?}/$name"
        done < <(entries "$INSTALL_DIR")
    fi
    while IFS= read -r name; do
        case "$name" in "$BACKUP_ID"|"$DRAINED") continue;; esac
        if present "$INSTALL_DIR/$name"; then rm -rf -- "${INSTALL_DIR:?}/$name"; fi
        mv -- "$bk/$name" "$INSTALL_DIR/" || fail=1
    done < <(entries "$bk")
    if [ "$fail" = "0" ]; then
        remove_ours "$bk" "$BACKUP_ID"
        return 0
    fi
    echo "[llama-update] CRITICAL: restore failed; previous install preserved at $bk" >&2
    return 1
}

# What a SIGKILL left, put right before anything reads the installed release or can exit.
# Only this helper's own directories are acted on; any other backup is listed in
# UNMARKED and left exactly as it is.
UNMARKED=""
if [ "$IN_PLACE" = "1" ]; then
    stranded=""
    while IFS= read -r name; do
        p="$INSTALL_DIR/$name"
        case "$name" in
            .llamaupd.*) remove_ours "$p" "$WORK_ID" ;;
            .old.*)
                if ! ours "$p" "$BACKUP_ID"; then
                    UNMARKED="$UNMARKED$p"$'\n'
                elif [ -e "$p/$COMMITTED" ]; then
                    remove_ours "$p" "$BACKUP_ID"
                elif [ -z "$stranded" ]; then
                    stranded="$p"
                else
                    UNMARKED="$UNMARKED$p"$'\n'
                fi ;;
        esac
    done < <(entries "$INSTALL_DIR")
    if [ -n "$stranded" ]; then
        echo "[llama-update] restoring the install an interrupted update left at $stranded"
        restore_in_place "$stranded" || exit 1
    fi
else
    # A backup beside the install is the whole previous tree, renamed in one step, so the
    # newest one is complete; it goes back only when nothing is installed.
    stranded=""
    while IFS= read -r name; do
        p="$parent/$name"
        case "$name" in
            ".$base.llamaupd."*) remove_ours "$p" "$WORK_ID" ;;
            "$base.old."*)
                if ours "$p" "$BACKUP_ID" && { [ -e "$p/$COMMITTED" ] || present "$INSTALL_DIR"; }; then
                    remove_ours "$p" "$BACKUP_ID"
                    continue
                fi
                case "${name#"$base.old."}" in ''|*[!0-9]*) continue;; esac
                if ! present "$INSTALL_DIR" && [ -d "$p" ] && [ ! -L "$p" ] \
                    && { [ -z "$stranded" ] || [ "$p" -nt "$stranded" ]; }; then
                    stranded="$p"
                fi ;;
        esac
    done < <(entries "$parent")
    if [ -n "$stranded" ]; then
        echo "[llama-update] restoring the install an interrupted update left at $stranded"
        mv -T -- "$stranded" "$INSTALL_DIR"
        rm -f -- "$INSTALL_DIR/$BACKUP_ID"
    fi
fi

# Nothing installed: no install dir, or a real directory holding only the lock and
# backups left as they are. What this run installs there becomes the image's own tree.
installed_entries() {
    entries "$INSTALL_DIR" | grep -vxF -e "$LOCK_NAME" | grep -v '^\.old\.' || true
}
if ! present "$INSTALL_DIR" \
    || { [ -d "$INSTALL_DIR" ] && [ ! -L "$INSTALL_DIR" ] && [ -z "$(installed_entries)" ]; }; then
    FRESH=1
fi

CUR="$(installed_tag)"
echo "[llama-update] install dir: $INSTALL_DIR"
echo "[llama-update] installed:   $CUR"

# --if-newer (what unsloth-studio-update runs) changes only the image's own tree, never
# next to a backup it cannot account for, and only for a release
# llama_cpp_freshness.is_behind would also offer: a lower base build or a bare bNNNN over
# a mix of the same base is not newer. The tag is pinned to what was compared, so the
# install cannot move to a release published since.
if [ "$IF_NEWER" = "1" ]; then
    if [ "$FRESH" != "1" ] && [ ! -e "$INSTALL_DIR/.unsloth-studio-owned" ]; then
        echo "[llama-update] $INSTALL_DIR was not installed by this image (no .unsloth-studio-owned); left as it is"
        echo "[llama-update] (update that build yourself, or run unsloth-llama-update to replace it)"
        exit 0
    fi
    if [ -n "$UNMARKED" ]; then
        echo "[llama-update] an interrupted update left a backup this helper cannot vouch for:" >&2
        printf '%s' "$UNMARKED" | sed 's/^/[llama-update]   /' >&2
        echo "[llama-update] llama.cpp was left as it is. If $INSTALL_DIR works, delete that backup;" >&2
        echo "[llama-update] if it does not, move the backup's contents back into it. Then retry." >&2
        exit 1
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

if [ -n "$UNMARKED" ]; then
    printf '%s' "$UNMARKED" | sed 's/^/[llama-update] left as it is (not a backup of this helper): /'
fi
[ "$FRESH" = "1" ] && echo "[llama-update] no llama.cpp at $INSTALL_DIR; installing it"

# work (and, for a volume, the backup) live under the install dir's own filesystem, so
# every swap step is a same-fs rename
if [ "$IN_PLACE" = "1" ]; then
    work="$(mktemp -d "$INSTALL_DIR/.llamaupd.XXXXXX")"
    backup="$(fresh_name "$INSTALL_DIR" ".old.")"
else
    work="$(mktemp -d "$parent/.$base.llamaupd.XXXXXX")"
    backup="$(fresh_name "$parent" "$base.old.")"
fi
touch "$work/$WORK_ID"
swap_done=0
backup_made=0
# The exit handler must never delete $backup while it is the ONLY copy: restore
# first, remove only once the new tree is active.
cleanup() {
    if [ "$swap_done" -ne 1 ] && [ "$backup_made" = "1" ]; then
        if [ "$IN_PLACE" = "1" ]; then
            restore_in_place "$backup" || true
        elif ! present "$INSTALL_DIR" && present "$backup"; then
            if ! mv -T -- "$backup" "$INSTALL_DIR" 2>/dev/null; then
                echo "[llama-update] CRITICAL: restore failed; previous install preserved at $backup" >&2
            fi
            rm -f -- "$INSTALL_DIR/$BACKUP_ID"
        fi
    fi
    remove_ours "$work" "$WORK_ID"
    if [ "$swap_done" = "1" ] && [ "$backup_made" = "1" ]; then
        if [ -L "$backup" ]; then rm -f -- "$backup"; else remove_ours "$backup" "$BACKUP_ID"; fi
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
    # made identified in the work dir, then renamed into place in one step
    mkdir "$work/backup"
    touch "$work/backup/$BACKUP_ID"
    mv -T -- "$work/backup" "$backup"
    backup_made=1
    while IFS= read -r name; do
        case "$name" in "$LOCK_NAME"|"${work##*/}"|"${backup##*/}"|.old.*) continue;; esac
        mv -t "$backup" "$INSTALL_DIR/$name"
    done < <(entries "$INSTALL_DIR")
    # every old entry is now in $backup, so from here a restore may clear the install
    # dir first; on disk, so a run after a SIGKILL knows it too. set -e means a failed
    # drain never reaches this
    : > "$backup/$DRAINED"
    if find "$new" -mindepth 1 -maxdepth 1 -exec mv -t "$INSTALL_DIR" {} +; then
        swap_done=1
        # durable before any of it is deleted: a kill during the delete leaves a backup
        # the next run discards instead of putting back over the new release
        : > "$backup/$COMMITTED"
    else
        echo "[llama-update] swap failed; restoring previous install" >&2
        exit 1
    fi
else
    if present "$INSTALL_DIR"; then
        mv -T -- "$INSTALL_DIR" "$backup"
        backup_made=1
    fi
    if mv -T -- "$new" "$INSTALL_DIR"; then
        swap_done=1
        if [ "$backup_made" = "1" ] && [ ! -L "$backup" ]; then
            touch "$backup/$BACKUP_ID"
            : > "$backup/$COMMITTED"
        fi
    else
        echo "[llama-update] swap failed; restoring previous install" >&2
        ! present "$backup" || mv -T -- "$backup" "$INSTALL_DIR"
        exit 1
    fi
fi

echo "[llama-update] installed now: $(installed_tag)"
echo "[llama-update] done (reload your model / re-run export to use it)"
