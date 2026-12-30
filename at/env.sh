# sourced by both GPU steps: unpack, runtime, r ARM PROGRAM ..
W="$AMD_CI_WORK"; O="$W/out"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128; mkdir -p "$O" "$RR" "$W/bins"
log() { echo "[$(date +%T)] $*" | tee -a "$O/job.log"; }
[ -d "$W/bins/common" ] || tar xzf "$W/art/at_bins.tar.gz" -C "$W/bins" || { log "no binaries"; exit 2; }
[ -d "$RR/lib" ] || curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1
r() { local a=$1 b=$2; shift 2; LD_LIBRARY_PATH="$W/bins/$a:$W/bins/common:$RR/lib:$RR/lib64:$RR/lib/llvm/lib" "$W/bins/common/$b" "$@"; }
