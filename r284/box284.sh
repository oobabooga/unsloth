#!/bin/bash
# Row 284 (g15 r49 49b) box driver, CPU only. usage: bash box284.sh WORKDIR SEL BUILDS
#   SEL = comma list of gemma,qwen4; BUILDS = comma list of native,avx2 (avx2 = GGML_NATIVE=OFF, AVX2 class, no AVX-512 / AVX-VNNI)
# Source: public ggml-org/llama.cpp tag b13559 archive (sha256 checked) + combo patch (#797 + #792 + 49b), patched file shas checked.
# One binary per build; arms by env only: R stock, A GGML_CPU_Q4K_ROUTE4=1 (#792), B A + GGML_CPU_REPACK_MMID_Q4K_EXACT=1 (49b), R_aa / B_aa.
set -u
W=${1:?workdir}; SEL=${2:-gemma,qwen4}; BUILDS=${3:-native}; K="$(cd "$(dirname "$0")" && pwd)"
has() { [[ ",$SEL," == *",$1,"* ]]; }
M=${MODEL_DIR:-$W/m}; O=$W/out; mkdir -p "$M" "$O"
LOG="$O/box.log"; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN GH_TOKEN GITHUB_TOKEN
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
J=${J:-$(nproc)}
TGZ_SHA=ec0c7b0c596143c8f2d897602a6666e67e99eeaafaa0e10181e3662d0b69ff8d
log "host $(hostname) $(nproc) cpus, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2), avx512f $(grep -c avx512f /proc/cpuinfo) avx512_vnni $(grep -c avx512_vnni /proc/cpuinfo) avx2 $(grep -c avx2 /proc/cpuinfo); SEL $SEL BUILDS $BUILDS"
if [ ! -f "$W/src/.patched_ok" ]; then
  [ -s "$W/src.tgz" ] || curl -fsSL --retry 3 -o "$W/src.tgz" https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13559.tar.gz || { log "FAILED: source fetch"; exit 2; }
  echo "$TGZ_SHA  $W/src.tgz" | sha256sum -c - || { log "FAILED: source tarball sha"; exit 2; }
  rm -rf "$W/src"; mkdir -p "$W/src"; tar -xzf "$W/src.tgz" -C "$W/src" --strip-components=1
  ( cd "$W/src" && sha256sum -c "$K/base.sha256" ) || { log "FAILED: base file shas (not b13559)"; exit 2; }
  ( cd "$W/src" && patch -p1 -s < "$K/${PATCH:-combo_797_792_49b_vs_b13559.patch}" ) || { log "FAILED: patch"; exit 2; }
  ( cd "$W/src" && sha256sum -c "$K/${PATCHED_SHA:-patched.sha256}" ) || { log "FAILED: patched file shas"; exit 2; }
  touch "$W/src/.patched_ok"
fi
for b in ${BUILDS//,/ }; do
  case $b in
    native) F="-DGGML_NATIVE=ON";;
    avx2)   F="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF";;
    *) log "unknown build $b"; exit 2;;
  esac
  B="$W/build_$b"
  if [ ! -x "$B/bin/llama-bench" ]; then
    cmake -S "$W/src" -B "$B" -DCMAKE_BUILD_TYPE=Release $F -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
      -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF > "$O/cmake_$b.log" 2>&1 || { log "FAILED: cmake $b"; tail -20 "$O/cmake_$b.log"; exit 2; }
    cmake --build "$B" -j "$J" --target llama-bench llama-perplexity > "$O/build_$b.log" 2>&1 || { log "FAILED: build $b"; tail -30 "$O/build_$b.log"; exit 2; }
  fi
  log "build $b: $(grep -E '^GGML_(NATIVE|AVX2|AVX512|AVX512_VNNI|AVX_VNNI):' "$B/CMakeCache.txt" | tr '\n' ' ')"
done
# models, sha256 pinned (HF LFS oids)
hf_get() { # repo path sha
  local f="$M/$2"
  if [ ! -s "$f" ]; then mkdir -p "$(dirname "$f")"; curl -fsSL --retry 3 -o "$f" "https://huggingface.co/$1/resolve/main/$2" || { log "FAILED: fetch $2"; exit 2; }; fi
  [ -f "$f.sha_ok" ] || { echo "$3  $f" | sha256sum -c - > /dev/null && touch "$f.sha_ok"; } || { log "FAILED: sha $2"; exit 2; }
  log "model ok $2 ($3)"
}
MODELS=()
if has gemma; then hf_get unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c; MODELS+=("$M/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"); fi
if has qwen4; then
  hf_get unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6
  hf_get unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
  MODELS+=("$M/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
fi
TEXT="$M/wiki.test.raw"
[ -s "$TEXT" ] || { curl -fsSL --retry 3 -o "$M/wikitext-2-raw-v1.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && \
  python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read('wikitext-2-raw/wiki.test.raw'))" "$M/wikitext-2-raw-v1.zip" "$TEXT"; } || { log "FAILED: wikitext"; exit 2; }
for i in $(seq 1 36); do l=$(awk '{print int($1)}' /proc/loadavg); [ "$l" -lt 2 ] && break; sleep 5; done; sleep 10
log "settled: loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
rc=0
for MD in "${MODELS[@]}"; do
  d=$(dirname "$MD"); bn=$(basename "$MD" | sed 's/-00001-of-0000[0-9].gguf//; s/.gguf$//'); cat "$d/$bn"*.gguf > /dev/null
  for b in ${BUILDS//,/ }; do
    ARMS="${ARMS:-R A B R_aa B_aa}"
    TEXT="$TEXT" ARMS="$ARMS" bash "$K/run284.sh" "$W/build_$b/bin" "$O/$b" "$MD" || rc=$?
  done
done
python3 "$K/summ284.py" "$O" | tee "$O/summary.txt"
log "box284 done rc $rc"
exit $rc
