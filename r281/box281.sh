#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Row 281 box driver (Linux, AMD CI gfx1151 runner, CPU only): r13 r108 GGML_CPU_FA_PACK_K8 on top of #802 (QUERY_TILES=1).
# Adapted from o1 row 268 box268.sh. No GPU is used.
# PARENT = r14.2 release source (sha-checked) + route4 #792 + #802 (51-fa-query-tiles, == 7ec94329 content; ops.cpp sha-checked)
# TEST   = PARENT + 108-fa-pack-k8 (ops.cpp sha-checked). Native CPU release builds of both, same flags.
# Steps: builds, unit gate (test bin, real worker teams, byte equal unset / 0 / trace / 1), models (sha256 checked) + wikitext,
#        teacher-forced exactness (llama-perplexity ub 64, P / OFF / ON / TRACE, QUERY_TILES=1 in all), server arms
#        (run281.py, pinned affinity, adaptive rounds), summ281.py.
# usage: bash box281.sh WORKDIR LEG      LEG = gemma (t8) | gemma16 (t16)
#        env ROUNDS (5), MAX_ROUNDS (10), DEADLINE_MIN (run281 budget, 200), LENGTHS (64,63,96,128), J (build jobs)
set -u
W=${1:?workdir}; LEGN=${2:?leg}; K="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$W/m" "$W/out"; M=${MODEL_DIR:-$W/m}
LOG="$W/out/box.log"; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
J=${J:-$(nproc)}; ROUNDS=${ROUNDS:-5}; MAX_ROUNDS=${MAX_ROUNDS:-10}; DEADLINE_MIN=${DEADLINE_MIN:-200}; LENGTHS=${LENGTHS:-64,63,96,128}
TGZ_SHA=06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2
OPS_BASE=f0267a0667bc2fefc7c61a3c19279c52f7f4f83929b0d18f8b7f6ff361119bd8
OPS_P=0109eceb79a366b84d7b54c27692116fbc6c4455ab66e3bc0892161dcc09b2e7
OPS_T=9e3087269ae8fbe80e6bed788e20d14856836ed226913bb5f374c295d2b0fdf5
REPACK_R4=4e6d201dd129170b88a9e82066ac28d14615b4219aacd93a7d4efb699c28a747
GEMMA_SHA=ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c
MTP_SHA=6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b
shachk() { echo "$1  $2" | sha256sum -c --quiet - || { log "FAILED: sha $2"; exit 2; }; log "sha ok $(basename "$2")"; }
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
t00=$(date +%s)
shachk 5c549c5ef6d3e97f47cf5f7d1ac6dab816bfc1c211b42d45494d3900d21d57e7 "$K/108-fa-pack-k8.patch"
shachk 888f11eb6c127fe71cb6872083b5b0ec1cc80b8925dbfe5ca7e9b5090d1aed0f "$K/51-fa-query-tiles.patch"
shachk 3e65bab8c6a1f478ba3e71c6f2abd66e86645656ba920fea1f33f21b84e415fe "$K/792-route4-a8250efab849.patch"

# ---- 1. sources + builds
T=$W/src.tgz
curl -fsSL --retry 3 -o "$T" "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz" || { log "FAILED: source fetch"; exit 2; }
shachk $TGZ_SHA "$T"
rm -rf "$W/sp" "$W/st"; mkdir -p "$W/sp"; tar -xzf "$T" -C "$W/sp" --strip-components=1
shachk $OPS_BASE "$W/sp/ggml/src/ggml-cpu/ops.cpp"
(cd "$W/sp" && patch -p1 -s < "$K/792-route4-a8250efab849.patch" && patch -p1 -s < "$K/51-fa-query-tiles.patch") || { log "FAILED: route4 / 51 patch"; exit 2; }
shachk $REPACK_R4 "$W/sp/ggml/src/ggml-cpu/repack.cpp"; shachk $OPS_P "$W/sp/ggml/src/ggml-cpu/ops.cpp"
cp -a "$W/sp" "$W/st"
(cd "$W/st" && patch -p1 -s < "$K/108-fa-pack-k8.patch") || { log "FAILED: 108 patch"; exit 2; }
shachk $OPS_T "$W/st/ggml/src/ggml-cpu/ops.cpp"
for t in p t; do
  cmake -S "$W/s$t" -B "$W/b$t" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF > "$W/out/cmake_$t.log" 2>&1 || { log "FAILED: cmake $t"; exit 2; }
  cmake --build "$W/b$t" -j "$J" --target llama-server llama-perplexity > "$W/out/build_$t.log" 2>&1 || { log "FAILED: build $t"; tail -30 "$W/out/build_$t.log"; exit 2; }
  log "built $t"
done
grep -E '^GGML_(NATIVE|OPENMP):' "$W/bt/CMakeCache.txt" | tee -a "$LOG"
grep -o -m1 -E 'avx512_vnni' /proc/cpuinfo > /dev/null && log "host has AVX-512 VNNI (route4 can engage)" || log "host has NO AVX-512 VNNI"
grep -q -w f16c /proc/cpuinfo && grep -q -w avx2 /proc/cpuinfo && log "host has AVX2 + F16C (PACK_K8 compiled in)" || log "host lacks AVX2/F16C"

# ---- 2. unit gate on the test build
g++ -O2 -std=c++17 -DFA_TEST_ROWS -I"$W/st/ggml/include" "$K/test-cpu-fa-pack-k8.cpp" -o "$W/bt/bin/test-cpu-fa-pack-k8" \
    -L"$W/bt/bin" -lggml-cpu -lggml-base -Wl,-rpath,"$W/bt/bin" || { log "FAILED: unit compile"; exit 2; }
python3 "$K/unit281.py" "$W/bt/bin/test-cpu-fa-pack-k8" "$W/out/unit" > "$W/out/unit.log" 2>&1; urc=$?
log "unit rc $urc: $(tail -1 "$W/out/unit.log")"
[ $urc -eq 0 ] || { log "FAILED: unit gate; timing not run"; exit 4; }

# ---- 3. models (sha256 checked) + wikitext
hf_get() { [ -s "$M/$2" ] || curl -fsSL --retry 5 -o "$M/$2" "https://huggingface.co/$1/resolve/main/$2" || { log "FAILED: $1/$2"; exit 2; }; shachk "$3" "$M/$2"; }
hf_get unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf $GEMMA_SHA
hf_get unsloth/gemma-4-26B-A4B-it-GGUF mtp-gemma-4-26B-A4B-it.gguf $MTP_SHA
WIKI=$W/m/wiki.test.raw
[ -s "$WIKI" ] || { curl -fsSL --retry 3 -o "$W/m/wikitext-2-raw-v1.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && \
  python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read('wikitext-2-raw/wiki.test.raw'))" "$W/m/wikitext-2-raw-v1.zip" "$WIKI"; } || { log "FAILED: wikitext"; exit 2; }

# ---- 4. settle
for i in $(seq 1 36); do l=$(awk '{print int($1)}' /proc/loadavg); [ "$l" -lt 2 ] && break; sleep 5; done; sleep 20
log "settled: loadavg $(cut -d' ' -f1-3 /proc/loadavg); RAM $(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo) GiB; nproc $(nproc)"

# ---- 5. leg: teacher-forced exactness, then server arms
case $LEGN in gemma) TH=8; PORT=18744;; gemma16) TH=16; PORT=18745;; *) log "FAILED: unknown leg $LEGN"; exit 2;; esac
GM=$M/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf; GD=$M/mtp-gemma-4-26B-A4B-it.gguf
O="$W/out/$LEGN"; mkdir -p "$O/ppl"; cat "$GM" "$GD" > /dev/null
for arm in P OFF ON TRACE; do
  case $arm in P) B=$W/bp/bin; E="";; OFF) B=$W/bt/bin; E="";; ON) B=$W/bt/bin; E="GGML_CPU_FA_PACK_K8=1";; TRACE) B=$W/bt/bin; E="GGML_CPU_FA_PACK_K8=trace";; esac
  env -u GGML_CPU_FA_PACK_K8 GGML_CPU_Q4K_ROUTE4=1 GGML_CPU_FA_QUERY_TILES=1 $E "$B/llama-perplexity" -m "$GM" -f "$WIKI" -c 4096 --chunks 1 -b 64 -ub 64 -t "$TH" -fa on --verbosity 4 \
      --kl-divergence-base "$O/ppl/$arm.kld" > "$O/ppl/$arm.log" 2>&1 || log "ppl $arm rc $?"
  sha256sum "$O/ppl/$arm.kld" | cut -d' ' -f1 > "$O/ppl/$arm.sha256"; rm -f "$O/ppl/$arm.kld"
  log "ppl $LEGN $arm: $(grep -m1 -o 'Final estimate.*' "$O/ppl/$arm.log") sha $(cut -c1-12 "$O/ppl/$arm.sha256") pack $(grep -c 'GGML_CPU_FA_PACK_K8 D=' "$O/ppl/$arm.log") route4 $(grep -c 'ROUTE4=1) engaged' "$O/ppl/$arm.log")"
done
cp -r "$W/out/unit" "$O/unit"
python3 -u "$K/run281.py" gemma "$W/bp/bin" "$W/bt/bin" "$O" --model "$GM" --draft "$GD" --text "$WIKI" \
    --threads "$TH" --rounds "$ROUNDS" --max-rounds "$MAX_ROUNDS" --band-target 2.0 --deadline-min "$DEADLINE_MIN" \
    --reps 3 --lengths "$LENGTHS" --no-cold --pin auto --port "$PORT" 2>&1 | tee -a "$LOG"
python3 "$K/summ281.py" "$O" | tee "$W/out/summary.txt"
log "=== box281 done $LEGN total $(( $(date +%s) - t00 )) s ==="
