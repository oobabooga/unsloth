#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# row 287 (o1 r204 kit, stacked on r14.2 + #792 + #802) box driver: CPU-only decode A/B for 204a GGML_CPU_FA_DECODE_ROWS (exact) and 204b GGML_CPU_FA_DECODE_SPLIT.
# No GPU. Boxes: AMD CI gfx1151 Linux runner (Zen 5, 16 cores) = primary; DEGIMA 10003 (5950X, AVX2, DDR4) = desktop leg;
#        remote Spark (Windows ARM64): unit + op bench only (tests need fork: run them under WSL or use --bench builds).
# Steps: r14.2 release source (sha-checked) = P; P + 204a + 204b = X. Native CPU builds, unit gates (bit-identical rows,
#        f64-distance split gate), op bench, models, run204.py server arms (gemma + qwen legs), summ204.py.
# usage: bash box204.sh WORKDIR [SEL]   SEL = comma list of gemma,qwen (default both)
#        env ROUNDS (3), THREADS (physical cores), SRC_TGZ, MODEL_DIR, J (build jobs), STOP_AFTER_UNIT=1, GGML_NATIVE
set -u
W=${1:?workdir}; SEL=${2:-gemma,qwen}; has() { [[ ",$SEL," == *",$1,"* ]]; }; K="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$W/m" "$W/out"; M=${MODEL_DIR:-$W/m}
LOG="$W/out/box.log"; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
J=${J:-$(nproc)}; ROUNDS=${ROUNDS:-3}
TH=${THREADS:-$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)}
TGZ_SHA=06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=

if [ ! -x "$W/bx/bin/llama-server" ] || [ ! -x "$W/bp/bin/llama-server" ]; then
  T=${SRC_TGZ:-$W/src.tgz}
  [ -s "$T" ] || curl -fsSL --retry 3 -o "$T" "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz" || { log "FAILED: source fetch"; exit 2; }
  echo "$TGZ_SHA  $T" | sha256sum -c --quiet - || { log "FAILED: source sha"; exit 2; }
  rm -rf "$W/sp" "$W/sx"; mkdir -p "$W/sp"; tar -xzf "$T" -C "$W/sp" --strip-components=1
  # row 287: stack what we ship first (r14.2 + #792 route4 + #802 query tiles / PACK_K8), on both P and X
  (cd "$W/sp" && patch -p1 -s < "$K/base_792_802.patch") || { log "FAILED: base_792_802 patch"; exit 2; }
  (cd "$W/sp" && sha256sum -c --quiet "$K/base.sha256") || { log "FAILED: base stack sha"; exit 2; }
  cp -a "$W/sp" "$W/sx"
  for p in 204a-cpu-fa-decode-rows 204b-cpu-fa-decode-split; do
    (cd "$W/sx" && patch -p1 -s < "$K/$p.patch") || { log "FAILED: $p"; exit 2; }
  done
  for t in p x; do
    cmake -S "$W/s$t" -B "$W/b$t" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=${GGML_NATIVE:-ON} -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF \
          -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF > "$W/out/cmake_$t.log" 2>&1 || { log "FAILED: cmake $t"; exit 2; }
    cmake --build "$W/b$t" -j "$J" --target llama-server > "$W/out/build_$t.log" 2>&1 || { log "FAILED: build $t"; tail -30 "$W/out/build_$t.log"; exit 2; }
  done
fi
(cd "$W/sx" && sha256sum -c --quiet "$K/x.sha256") || { log "FAILED: patched ops.cpp sha"; exit 2; }
log "threads $TH; $(grep -m1 'model name' /proc/cpuinfo); stack env: GGML_CPU_Q4K_ROUTE4=${GGML_CPU_Q4K_ROUTE4:-} GGML_CPU_FA_QUERY_TILES=${GGML_CPU_FA_QUERY_TILES:-} GGML_CPU_FA_PACK_K8=${GGML_CPU_FA_PACK_K8:-}"

# unit gates: 204a bit-identical (12 cases incl. sinks, softcap, ALiBi, pos mask, 2 streams), 204b f64 distance <= stock
for u in rows split; do
  g++ -O2 -std=c++17 -I"$W/sx/ggml/include" "$W/sx/tests/test-cpu-fa-decode-$u.cpp" -o "$W/bx/bin/test-cpu-fa-decode-$u" \
      -L"$W/bx/bin" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$W/bx/bin" || { log "FAILED: unit compile $u"; exit 2; }
  "$W/bx/bin/test-cpu-fa-decode-$u" > "$W/out/unit_$u.log" 2>&1; rc=$?
  log "unit $u rc $rc: $(tail -1 "$W/out/unit_$u.log")"
  [ $rc -eq 0 ] || { log "FAILED: unit $u; timing not run"; exit 4; }
done
# op bench (min/median of 40 calls), switch off/on alternated
for n in $TH $((TH/2)); do for m in 0 1 1 0; do
  GGML_CPU_FA_DECODE_ROWS=$m "$W/bx/bin/test-cpu-fa-decode-rows" --bench $n >> "$W/out/op_rows.txt"
  GGML_CPU_FA_DECODE_SPLIT=$m "$W/bx/bin/test-cpu-fa-decode-split" --bench $n >> "$W/out/op_split.txt"
done; done
[ "${STOP_AFTER_UNIT:-0}" = 1 ] && { log "STOP_AFTER_UNIT"; exit 0; }

hf_get() { [ -s "$M/$2" ] || { curl -fsSL --retry 3 -o "$M/$2" "https://huggingface.co/$1/resolve/main/$2"; } || { log "FAILED: $1/$2"; exit 2; }; }
if has gemma; then
  hf_get unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
  hf_get unsloth/gemma-4-26B-A4B-it-GGUF mtp-gemma-4-26B-A4B-it.gguf
fi
has qwen && hf_get unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-UD-Q4_K_XL.gguf
WIKI=$M/wiki.test.raw
[ -s "$WIKI" ] || { curl -fsSL --retry 3 -o "$M/wt.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && \
  (cd "$M" && unzip -o -q wt.zip && cp wikitext-2-raw/wiki.test.raw .); } || { log "FAILED: wikitext"; exit 2; }
sleep 30  # let the build load settle
if has gemma; then
  python3 "$K/run204.py" gemma "$W/bp/bin" "$W/bx/bin" "$W/out/gemma" --model "$M/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf" \
      --draft "$M/mtp-gemma-4-26B-A4B-it.gguf" --text "$WIKI" --threads "$TH" --rounds "$ROUNDS" 2>&1 | tee -a "$LOG"
  python3 "$K/summ204.py" "$W/out/gemma" > "$W/out/gemma_verdict.txt"; log "gemma: $(grep -E 'verdict_R' "$W/out/gemma_verdict.txt" | tr -d '\n')"
fi
if has qwen; then
  python3 "$K/run204.py" qwen "$W/bp/bin" "$W/bx/bin" "$W/out/qwen" --model "$M/Qwen3.5-9B-UD-Q4_K_XL.gguf" \
      --text "$WIKI" --threads "$TH" --rounds "$ROUNDS" --port 18805 2>&1 | tee -a "$LOG"
  python3 "$K/summ204.py" "$W/out/qwen" > "$W/out/qwen_verdict.txt"; log "qwen: $(grep -E 'verdict_R' "$W/out/qwen_verdict.txt" | tr -d '\n')"
fi
log "box204 done"
# row 287: record the model shas (public, anonymous HF)
(cd "$M" && sha256sum *.gguf 2>/dev/null) | tee "$W/out/models.sha256" | tee -a "$LOG"
