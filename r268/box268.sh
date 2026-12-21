#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Row 268 box driver (o1 r193): GGML_CPU_FA_QUERY_TILES (a1 r51 51-fa-query-tiles) CPU-only server A/B. No GPU is used.
# Boxes: AMD CI gfx1151 Linux runner (Ryzen AI MAX+ 395, Zen 5, AVX-512 VNNI: route4 engages) = primary;
#        any x86-64 Linux with AVX-512 VNNI and >= 48 GB RAM (Vast Zen 4); DEGIMA 10003 (5950X, AVX2: route4 inert, label it).
# Steps: r14.2 release source (sha-checked) + route4 (#792, a8250efab849) = PARENT tree; PARENT + 51 patch = X tree.
#        Native CPU builds of both (same flags), unit gate (real 8/12/16-worker teams), models + wikitext, load settle,
#        teacher-forced exactness (llama-perplexity, ub 64 / 512 so every ubatch is engaged), run268.py server arms, summ268.py.
# usage: bash box268.sh WORKDIR SEL     SEL = comma list of gemma (t8), gemma16 (t16), qwen (Qwen3.5-9B t12); default gemma,qwen
#        env ROUNDS (5), QUICK=1 (smoke: 1 round, few lengths), SRC_TGZ (pre-downloaded tarball), MODEL_DIR (pre-fetched GGUFs),
#        J (build jobs), STOP_AFTER_UNIT=1 (build + unit gate only), GGML_NATIVE / CMAKE_EXTRA (cross-ISA builds)
set -u
W=${1:?workdir}; SEL=${2:-gemma,qwen}; has() { [[ ",$SEL," == *",$1,"* ]]; }; K="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$W/m" "$W/out"; M=${MODEL_DIR:-$W/m}
LOG="$W/out/box.log"; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
J=${J:-$(nproc)}; ROUNDS=${ROUNDS:-5}; Q=""; [ "${QUICK:-0}" = 1 ] && { Q="--quick"; ROUNDS=1; }
TGZ_SHA=06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2
OPS_BASE=f0267a0667bc2fefc7c61a3c19279c52f7f4f83929b0d18f8b7f6ff361119bd8; OPS_X=0109eceb79a366b84d7b54c27692116fbc6c4455ab66e3bc0892161dcc09b2e7
REPACK_BASE=0f3ebd3f672661c9ac2d46653e8ecb3493dbd4ab5748f7c339159b4a0cf82233; REPACK_R4=4e6d201dd129170b88a9e82066ac28d14615b4219aacd93a7d4efb699c28a747
shachk() { echo "$1  $2" | sha256sum -c --quiet - || { log "FAILED: sha $2"; exit 2; }; }
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=

# ---- 1. sources: P = r14.2 + route4, X = P + 51
if [ ! -x "$W/bx/bin/llama-server" ] || [ ! -x "$W/bp/bin/llama-server" ]; then
  T=${SRC_TGZ:-$W/src.tgz}
  [ -s "$T" ] || curl -fsSL --retry 3 -o "$T" "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz" || { log "FAILED: source fetch"; exit 2; }
  shachk $TGZ_SHA "$T"
  rm -rf "$W/sp" "$W/sx"; mkdir -p "$W/sp"; tar -xzf "$T" -C "$W/sp" --strip-components=1
  shachk $REPACK_BASE "$W/sp/ggml/src/ggml-cpu/repack.cpp"; shachk $OPS_BASE "$W/sp/ggml/src/ggml-cpu/ops.cpp"
  (cd "$W/sp" && patch -p1 -s < "$K/792-route4-a8250efab849.patch") || { log "FAILED: route4 patch"; exit 2; }
  shachk $REPACK_R4 "$W/sp/ggml/src/ggml-cpu/repack.cpp"
  cp -a "$W/sp" "$W/sx"
  (cd "$W/sx" && patch -p1 -s < "$K/51-fa-query-tiles.patch") || { log "FAILED: 51 patch"; exit 2; }
  shachk $OPS_X "$W/sx/ggml/src/ggml-cpu/ops.cpp"
  for t in p x; do
    cmake -S "$W/s$t" -B "$W/b$t" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=${GGML_NATIVE:-ON} -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF \
          -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF ${CMAKE_EXTRA:-} > "$W/out/cmake_$t.log" 2>&1 || { log "FAILED: cmake $t"; exit 2; }
    cmake --build "$W/b$t" -j "$J" --target llama-server llama-perplexity > "$W/out/build_$t.log" 2>&1 || { log "FAILED: build $t"; tail -30 "$W/out/build_$t.log"; exit 2; }
  done
fi
grep -E '^GGML_(NATIVE|AVX512|AVX512_VNNI|AVX2):' "$W/bx/CMakeCache.txt" | tee -a "$LOG"
grep -o -m1 -E 'avx512_vnni|avx512vnni' /proc/cpuinfo > /dev/null && log "host has AVX-512 VNNI (route4 can engage)" || log "host has NO AVX-512 VNNI: route4 is inert in every arm (label the leg)"

# ---- 2. unit gate (real worker teams on this box)
g++ -O2 -std=c++17 -I"$W/sx/ggml/include" "$W/sx/tests/test-cpu-fa-query-tiles.cpp" -o "$W/bx/bin/test-cpu-fa-query-tiles" \
    -L"$W/bx/bin" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$W/bx/bin" || { log "FAILED: unit compile"; exit 2; }
python3 "$K/unit268.py" "$W/bx/bin/test-cpu-fa-query-tiles" "$W/out/unit" > "$W/out/unit.log" 2>&1; urc=$?
log "unit rc $urc: $(tail -1 "$W/out/unit.log")"
[ $urc -eq 0 ] || { log "FAILED: unit gate; timing not run"; exit 4; }
[ "${STOP_AFTER_UNIT:-0}" = 1 ] && { log "STOP_AFTER_UNIT"; exit 0; }

# ---- 3. models + wikitext
hf_get() { [ -s "$M/$2" ] || { mkdir -p "$(dirname "$M/$2")"; curl -fsSL --retry 3 -o "$M/$2" "https://huggingface.co/$1/resolve/main/$2"; } || { log "FAILED: $1/$2"; exit 2; }; }
if has gemma || has gemma16; then
  hf_get unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
  hf_get unsloth/gemma-4-26B-A4B-it-GGUF mtp-gemma-4-26B-A4B-it.gguf
fi
has qwen && hf_get unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-UD-Q4_K_XL.gguf
WIKI=$W/m/wiki.test.raw
[ -s "$WIKI" ] || { curl -fsSL --retry 3 -o "$W/m/wikitext-2-raw-v1.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && \
  python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read('wikitext-2-raw/wiki.test.raw'))" "$W/m/wikitext-2-raw-v1.zip" "$WIKI"; } || { log "FAILED: wikitext"; exit 2; }

# ---- 4. settle + page-cache prewarm
for i in $(seq 1 36); do l=$(awk '{print int($1)}' /proc/loadavg); [ "$l" -lt 2 ] && break; sleep 5; done; sleep 20
log "settled: loadavg $(cut -d' ' -f1-3 /proc/loadavg); RAM $(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo) GiB; nproc $(nproc)"

# ---- 5. per leg: teacher-forced exactness, then server arms
leg() {  # name model draft threads ub port outdir
  local name=$1 mdl=$2 drf=$3 th=$4 ub=$5 port=$6 O="$W/out/$7"
  mkdir -p "$O/ppl"; cat "$mdl" ${drf:+"$drf"} > /dev/null
  # every ubatch of $ub queries goes through the engaged FA path at $th workers (unit predicate)
  for arm in P OFF ON TRACE; do
    case $arm in P) B=$W/bp/bin; E="";; OFF) B=$W/bx/bin; E="";; ON) B=$W/bx/bin; E="GGML_CPU_FA_QUERY_TILES=1";; TRACE) B=$W/bx/bin; E="GGML_CPU_FA_QUERY_TILES=trace";; esac
    env GGML_CPU_Q4K_ROUTE4=1 $E "$B/llama-perplexity" -m "$mdl" -f "$WIKI" -c 4096 --chunks 1 -b "$ub" -ub "$ub" -t "$th" -fa on --verbosity 4 \
        --kl-divergence-base "$O/ppl/$arm.kld" > "$O/ppl/$arm.log" 2>&1 || log "ppl $name $arm rc $?"
    sha256sum "$O/ppl/$arm.kld" | cut -d' ' -f1 > "$O/ppl/$arm.sha256"; rm -f "$O/ppl/$arm.kld"
    log "ppl $name $arm: $(grep -m1 -o 'Final estimate.*' "$O/ppl/$arm.log") sha $(cut -c1-12 "$O/ppl/$arm.sha256") tiles $(grep -c 'GGML_CPU_FA_QUERY_TILES Q=' "$O/ppl/$arm.log") route4 $(grep -c 'ROUTE4=1) engaged' "$O/ppl/$arm.log")"
  done
  cp -r "$W/out/unit" "$O/unit"
  python3 -u "$K/run268.py" "$name" "$W/bp/bin" "$W/bx/bin" "$O" --model "$mdl" ${drf:+--draft "$drf"} --text "$WIKI" \
      --threads "$th" --rounds "$ROUNDS" --port "$port" $Q 2>&1 | tee -a "$LOG"
}
GM=$M/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf; GD=$M/mtp-gemma-4-26B-A4B-it.gguf
has gemma   && leg gemma "$GM" "$GD" 8 64 18744 gemma
has gemma16 && leg gemma "$GM" "$GD" 16 64 18745 gemma16
has qwen    && leg qwen  "$M/Qwen3.5-9B-UD-Q4_K_XL.gguf" "" 12 512 18431 qwen
python3 "$K/summ268.py" $(for d in gemma gemma16 qwen; do [ -d "$W/out/$d" ] && echo "$W/out/$d"; done) | tee "$W/out/summary.txt"
log "box268 done"
