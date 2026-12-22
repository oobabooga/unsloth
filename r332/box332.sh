#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# row 332: GGML_CPU_REPACK_Q51 (r12 r119) CPU only. P = r14.2 release source + #792 + #802 (the CPU pins r15 carries, on in every arm), X = P + 119-q51-rows16.patch.
# usage: bash box332.sh WORKDIR     env ROUNDS (5) NPRED (512) THREADS (physical cores) J SRC_TGZ MODEL_DIR STOP_AFTER_UNIT=1
set -u
W=${1:?workdir}; K=$(cd "$(dirname "$0")" && pwd); mkdir -p "$W/m" "$W/out"; M=${MODEL_DIR:-$W/m}; LOG=$W/out/box.log; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }; die() { log "FAILED: $1"; exit "${2:-2}"; }
J=${J:-$(nproc)}; TH=${THREADS:-$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)}; export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
grep -qw avx512_vnni /proc/cpuinfo && grep -qw avx512bw /proc/cpuinfo || die "no AVX-512 VNNI: the patch cannot engage here" 5
python3 "$K/summ332.py" --selftest || die "selftest"
T=${SRC_TGZ:-$W/src.tgz}; [ -s "$T" ] || curl -fsSL --retry 3 -o "$T" https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz || die "source fetch"
echo "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2  $T" | sha256sum -c --quiet - || die "source sha"
if [ ! -x "$W/bx/bin/llama-server" ]; then
  for t in p x; do mkdir -p "$W/s$t"; tar -xzf "$T" -C "$W/s$t" --strip-components=1; (cd "$W/s$t" && patch -p1 -s < "$K/base_792_802.patch" && sha256sum -c --quiet "$K/base.sha256") || die "base stack"; done; (cd "$W/sx" && patch -p1 -s < "$K/119-q51-rows16.patch") || die "patch"
  for t in p x; do
    cmake -S "$W/s$t" -B "$W/b$t" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF > "$W/out/cmake_$t.log" 2>&1 || die "cmake $t"
    cmake --build "$W/b$t" -j "$J" --target llama-server > "$W/out/build_$t.log" 2>&1 || { tail -30 "$W/out/build_$t.log"; die "build $t"; }
  done
fi
g++ -O2 -std=c++17 -march=native -DSCALED -I"$W/sx/ggml/include" "$K/unit_q51.cpp" -o "$W/unit_q51" -L"$W/bx/bin" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$W/bx/bin" || die "unit compile"
"$W/unit_q51" 0 2 0 > "$W/out/unit_off.txt" 2>&1 || die "unit off: $(tail -1 "$W/out/unit_off.txt")" 4
GGML_CPU_REPACK_Q51=1 COLD=1 "$W/unit_q51" 1 1 12 > "$W/out/unit_on.txt" 2>&1 || die "unit on: $(tail -1 "$W/out/unit_on.txt")" 4
[ "$(grep ^check "$W/out/unit_off.txt")" = "$(grep ^check "$W/out/unit_on.txt")" ] && [ "$(grep -c ^check "$W/out/unit_on.txt")" = 8 ] || die "unit: packed bytes differ from the raw ones" 4
gcc -O3 -march=native -fopenmp "$K/membw.c" -o "$W/membw" && OMP_NUM_THREADS=$TH "$W/membw" | tee "$W/out/membw.txt" | tee -a "$LOG"
log "unit ok (8 widths, same bytes); cold operator, 1 thread, median raw/packed: $(awk '/^cold/{k=$2" rows, "$3" shared"; print k"\t"($5+$7)/($6+$8)}' "$W/out/unit_on.txt" | sort -t"$(printf '\t')" -k1,1 -k2,2n | awk -F'\t' '{v[$1]=v[$1]" "$2; n[$1]++} END{for(k in v){split(v[k],x," "); printf "%s: %.2fx; ", k, x[int((n[k]+1)/2)]}}')"
[ "${STOP_AFTER_UNIT:-0}" = 1 ] && { log STOP_AFTER_UNIT; exit 0; }
get() { [ -s "$M/$2" ] || curl -fsSL --retry 3 -o "$M/$2" "https://huggingface.co/$1/resolve/main/$2" || die "$1/$2"; }
G=gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf; get unsloth/gemma-4-26B-A4B-it-GGUF $G; get unsloth/gemma-4-26B-A4B-it-GGUF mtp-gemma-4-26B-A4B-it.gguf
[ -s "$M/wiki.test.raw" ] || { curl -fsSL --retry 3 -o "$M/wt.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && (cd "$M" && unzip -o -q wt.zip && cp wikitext-2-raw/wiki.test.raw .); } || die "wikitext"
(cd "$M" && sha256sum *.gguf) | tee "$W/out/models.sha256"; sleep 30
log "threads $TH; $(grep -m1 'model name' /proc/cpuinfo); $(free -g | awk '/Mem/{print $2" GB RAM, "$7" free"}')"
python3 "$K/run332.py" "$W/bp/bin" "$W/bx/bin" "$W/out/gemma" --model "$M/$G" --draft "$M/mtp-gemma-4-26B-A4B-it.gguf" --text "$M/wiki.test.raw" --threads "$TH" --rounds "${ROUNDS:-5}" --n-predict "${NPRED:-512}" 2>&1 | tee -a "$LOG"
python3 "$K/summ332.py" "$W/out/gemma" | tee "$W/out/verdict.txt"; log "box332 done: $(grep '"verdict"' "$W/out/verdict.txt")"
