#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# row 328 (o1 r209, from row 287's box287.sh) box driver: CPU-only decode A/B for a2 r53 GGML_CPU_FA_V4 on top of GGML_CPU_FA_DECODE_ROWS=1.
# Source: r14.2 release (sha checked) + #792 + #802 + 204a = P (what #802 ships); P + 53-fa-v4 = X; X + 53c-count-only = C (counts, never timed).
# usage: bash box328.sh WORKDIR gemma|qwen     env ROUNDS (5), NPRED (512), THREADS (physical cores), SRC_TGZ, MODEL_DIR, J, STOP_AFTER_UNIT=1
set -u
W=${1:?workdir}; SEL=${2:-gemma}; has() { [[ ",$SEL," == *",$1,"* ]]; }; K="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$W/m" "$W/out"; M=${MODEL_DIR:-$W/m}
LOG="$W/out/box.log"; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
J=${J:-$(nproc)}; ROUNDS=${ROUNDS:-5}; NPRED=${NPRED:-512}
TH=${THREADS:-$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)}
TGZ_SHA=06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=

if [ ! -x "$W/bc/bin/llama-server" ] || [ ! -x "$W/bx/bin/llama-server" ] || [ ! -x "$W/bp/bin/llama-server" ]; then
  T=${SRC_TGZ:-$W/src.tgz}
  [ -s "$T" ] || curl -fsSL --retry 3 -o "$T" "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz" || { log "FAILED: source fetch"; exit 2; }
  echo "$TGZ_SHA  $T" | sha256sum -c --quiet - || { log "FAILED: source sha"; exit 2; }
  rm -rf "$W/sp" "$W/sx"; mkdir -p "$W/sp"; tar -xzf "$T" -C "$W/sp" --strip-components=1
  (cd "$W/sp" && patch -p1 -s < "$K/base_792_802.patch") || { log "FAILED: base_792_802 patch"; exit 2; }
  (cd "$W/sp" && sha256sum -c --quiet "$K/base.sha256") || { log "FAILED: base stack sha"; exit 2; }
  (cd "$W/sp" && patch -p1 -s < "$K/204a-cpu-fa-decode-rows.patch") || { log "FAILED: 204a"; exit 2; }
  cp -a "$W/sp" "$W/sx"; (cd "$W/sx" && patch -p1 -s < "$K/53-fa-v4.patch") || { log "FAILED: 53-fa-v4"; exit 2; }
  cp -a "$W/sx" "$W/sc"; (cd "$W/sc" && patch -p1 -s < "$K/53c-count-only.patch") || { log "FAILED: 53c-count-only"; exit 2; }
  for t in p x c; do (cd "$W/s$t" && sha256sum -c --quiet "$K/$t.sha256") || { log "FAILED: patched ops.cpp sha $t"; exit 2; }; done
  for t in p x c; do
    cmake -S "$W/s$t" -B "$W/b$t" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=${GGML_NATIVE:-ON} -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF \
          -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF > "$W/out/cmake_$t.log" 2>&1 || { log "FAILED: cmake $t"; exit 2; }
    cmake --build "$W/b$t" -j "$J" --target llama-server > "$W/out/build_$t.log" 2>&1 || { log "FAILED: build $t"; tail -30 "$W/out/build_$t.log"; exit 2; }
  done
fi
log "threads $TH; $(grep -m1 'model name' /proc/cpuinfo); stack env: GGML_CPU_Q4K_ROUTE4=${GGML_CPU_Q4K_ROUTE4:-} GGML_CPU_FA_QUERY_TILES=${GGML_CPU_FA_QUERY_TILES:-} GGML_CPU_FA_PACK_K8=${GGML_CPU_FA_PACK_K8:-}"

python3 "$K/summ328.py" --selftest || { log "FAILED: summ328 selftest"; exit 2; }
# unit gate: grouped rows bit-identical to one row at a time (12 cases incl. sinks, softcap, ALiBi, position mask, 2 streams), V4 unset and set
# the test swallows every log line but its own marker: let the new kernel's trace through, so the gate below can see it
sed 's/^    if (strstr(text, "GGML_CPU_FA_DECODE_ROWS engaged")) {/    if (strstr(text, "GGML_CPU_FA_V4 engaged")) fputs(text, stderr);\n&/' "$W/sx/tests/test-cpu-fa-decode-rows.cpp" > "$W/out/unit.cpp"
g++ -O2 -std=c++17 -I"$W/sx/ggml/include" "$W/out/unit.cpp" -o "$W/bx/bin/test-cpu-fa-decode-rows" \
    -L"$W/bx/bin" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$W/bx/bin" || { log "FAILED: unit compile"; exit 2; }
for m in 0 1 trace; do
  GGML_CPU_FA_V4=$m "$W/bx/bin/test-cpu-fa-decode-rows" > "$W/out/unit_v4_$m.log" 2>&1; rc=$?
  log "unit V4=$m rc $rc: $(tail -1 "$W/out/unit_v4_$m.log")"; [ $rc -eq 0 ] || { log "FAILED: unit; timing not run"; exit 4; }
done
grep -q "GGML_CPU_FA_V4 engaged" "$W/out/unit_v4_trace.log" || { log "FAILED: unit test never reached the new kernel"; exit 4; }
for n in $TH $((TH/2)); do for m in 0 1 1 0; do echo "V4=$m threads=$n"; GGML_CPU_FA_DECODE_ROWS=1 GGML_CPU_FA_V4=$m "$W/bx/bin/test-cpu-fa-decode-rows" --bench $n; done; done > "$W/out/op_v4.txt" 2>&1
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
  python3 "$K/run328.py" gemma "$W/bp/bin" "$W/bx/bin" "$W/bc/bin" "$W/out/gemma" --model "$M/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf" \
      --draft "$M/mtp-gemma-4-26B-A4B-it.gguf" --text "$WIKI" --threads "$TH" --rounds "$ROUNDS" --n-predict "$NPRED" 2>&1 | tee -a "$LOG"
  python3 "$K/summ328.py" "$W/out/gemma" > "$W/out/gemma_verdict.txt"; log "gemma: $(grep -E '"verdict"' "$W/out/gemma_verdict.txt" | tr -d '\n')"
fi
if has qwen; then
  python3 "$K/run328.py" qwen "$W/bp/bin" "$W/bx/bin" "$W/bc/bin" "$W/out/qwen" --model "$M/Qwen3.5-9B-UD-Q4_K_XL.gguf" \
      --text "$WIKI" --threads "$TH" --rounds "$ROUNDS" --n-predict "$NPRED" --port 18805 2>&1 | tee -a "$LOG"
  python3 "$K/summ328.py" "$W/out/qwen" > "$W/out/qwen_verdict.txt"; log "qwen: $(grep -E '"verdict"' "$W/out/qwen_verdict.txt" | tr -d '\n')"
fi
log "box328 done"
# record the model shas (public, anonymous HF)
(cd "$M" && sha256sum *.gguf 2>/dev/null) | tee "$W/out/models.sha256" | tee -a "$LOG"
