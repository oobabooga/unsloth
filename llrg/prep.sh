#!/bin/bash
# llrg prep (GPU masked, no token): for base and head, download the PUBLIC Vulkan release bundle + source tarball
# (sha256 = GitHub release digest, pinned in assets.env), build the grafted test binaries from the exact source
# (builders/graft.py: CPU-only cmake of the test targets, RUNPATH $ORIGIN), and generate the tiny GGUFs with the
# base arm's test-llama-archs + release llama-quantize. Output: $LLRG_PREP/art/{graft_base,graft_head,models}.tgz + info/.
# Usage: bash llrg/prep.sh [WORK]  (WORK defaults to $AMD_CI_WORK)
set +e
L="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${1:-${AMD_CI_WORK:?}}"
P="$W/prep"; A="$P/art"; I="$A/info"; D="$P/dl"
mkdir -p "$A" "$I" "$D"
exec > >(tee -a "$I/prep.log") 2>&1
# shellcheck disable=SC1091
source "$L/assets.env"
export LLRG_ASSETS="$L/assets"; bash "$L/join_assets.sh" "$LLRG_ASSETS"
t0=$(date +%s)
NP=${LLRG_PREP_JOBS:-$(nproc)}; CPUS="${LLRG_PREP_CPUS:-0-$(($(nproc) - 1))}"
export LLAMA_REGRESS_CPUS="$CPUS" WORKSPACE="$P/ws"
echo "runner ${RUNNER_NAME:-local} nproc $NP cpus $CPUS"
for t in cmake ninja patchelf rsync c++ python3 curl taskset; do echo "$t: $(command -v $t)"; done
if ! command -v ninja > /dev/null || ! command -v patchelf > /dev/null || ! command -v cmake > /dev/null; then
  python3 -m venv "$P/bvenv" && "$P/bvenv/bin/pip" -q install cmake ninja patchelf > "$I/pip.log" 2>&1
  export PATH="$P/bvenv/bin:$PATH"
fi

dl() {  # url sha256 dest
  local url="$1" sha="$2" dest="$3" got
  if [ -f "$dest" ] && [ "$(sha256sum "$dest" | cut -d' ' -f1)" = "$sha" ]; then echo "cached $(basename "$dest")"; return 0; fi
  curl -sfL --retry 3 -o "$dest.part" "$url" || { echo "FATAL: download $url"; return 1; }
  got=$(sha256sum "$dest.part" | cut -d' ' -f1)
  [ "$got" = "$sha" ] || { echo "FATAL: sha256 $url got $got want $sha"; rm -f "$dest.part"; return 1; }
  mv "$dest.part" "$dest"; echo "ok $(basename "$dest") $sha"
}

fail=0
for arm in base head; do
  tag_var="${arm^^}_TAG"; tag="${!tag_var}"
  vk_url_var="${arm^^}_VULKAN_URL"; vk_sha_var="${arm^^}_VULKAN_SHA"
  src_url_var="${arm^^}_SRC_URL"; src_sha_var="${arm^^}_SRC_SHA"
  vk="$D/$(basename "${!vk_url_var}")"; src="$D/$(basename "${!src_url_var}")"
  dl "${!vk_url_var}" "${!vk_sha_var}" "$vk" || { fail=1; continue; }
  dl "${!src_url_var}" "${!src_sha_var}" "$src" || { fail=1; continue; }
  S="$P/src/$arm"; rm -rf "$S"; mkdir -p "$S" && tar -xzf "$src" -C "$S"
  top=$(dirname "$(find "$S" -maxdepth 3 -name test-backend-ops.cpp -path '*/tests/*' | head -1)")
  top=$(dirname "$top")
  [ -f "$top/CMakeLists.txt" ] || { echo "FATAL: $arm: no source tree in $src"; fail=1; continue; }
  echo "$arm $tag: source $top"
  tb=$(date +%s)
  python3 -u "$L/graft/graft.py" --tag "$arm" --src "$top" --tarball "$vk" --realshapes "$L/data/realshapes.json" \
    --jobs "$NP" --no-sanity > "$I/graft_$arm.log" 2>&1
  rc=$?; echo "graft $arm rc=$rc in $(( $(date +%s) - tb )) s"; tail -5 "$I/graft_$arm.log"
  G="$WORKSPACE/temp/llama_regress/graft/$arm"
  [ "$rc" = 0 ] && [ -x "$G/test-backend-ops" ] || { echo "FATAL: graft $arm"; grep -E "error|FAILED" "$I/graft_$arm.log" | head -20; fail=1; continue; }
  cp "$G/manifest.json" "$I/graft_$arm.manifest.json"
  grep -E "^(LLAMA_OPENSSL|OPENSSL_FOUND|OpenSSL_FOUND|CMAKE_CXX_COMPILER):" "$WORKSPACE/temp/llama_regress/build/$arm/CMakeCache.txt" > "$I/cmake_$arm.txt"
  ( cd "$G" && tar -czf "$A/graft_$arm.tgz" $(ls -1 | grep '^test-') ) || fail=1
  # the graft resolves libllama / libggml from the release (ldd from graft.py's manifest)
  python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print('libs not from release:', m['libs_not_from_release'])" "$G/manifest.json"
done

if [ "$fail" = 0 ]; then
  tm=$(date +%s)
  python3 -u "$L/tiny_gen.py" --graft "$WORKSPACE/temp/llama_regress/graft/base" \
    --release "$WORKSPACE/temp/llama_regress/releases/base/vulkan" --want "$L/models.json" --out "$P/models" > "$I/tiny.log" 2>&1
  rc=$?; echo "tiny models rc=$rc in $(( $(date +%s) - tm )) s"; tail -3 "$I/tiny.log"
  cp "$P/models/manifest.json" "$I/models_manifest.json" 2>/dev/null
  ( cd "$P/models" && tar -czf "$A/models.tgz" $(ls -1 | grep '\.gguf$') ) || fail=1
  [ "$rc" = 0 ] || fail=1
fi
( cd "$A" && sha256sum ./*.tgz ) | tee "$I/art_sha.txt"
echo "=== PREP DONE fail=$fail total $(( $(date +%s) - t0 )) s ==="
[ "$fail" = 0 ]
