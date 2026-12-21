#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Row 259 box driver (o1 r187): width-routed CPU_REPACK MUL_MAT_ID (GGML_CPU_REPACK_MMID_GEMM), CPU only, no GPU used.
# Boxes: AMD CI gfx1151 Linux runner (Zen 5, AVX-512), DEGIMA 12001 / any AVX2 x86 Linux, any non-AMX x86 Linux.
# Steps: r14.2 source (unslothai/llama.cpp e920221, repack.cpp sha checked before and after the patch) + 259 patch,
#        native CPU build, unit gate (test_mmid_route, G1-G4 on this ISA), load settle, model fetch + page-cache pre-warm,
#        then run259.sh (R / G / N / R_aa / G_aa interleaved, engagement probe, KLD + greedy), then summ259.py.
# usage: bash box259.sh WORKDIR SEL   SEL = comma list of gemma,qwen4,gptoss (or all)      (needs cmake, g++, curl, python3 with numpy, ~60 GB disk; anonymous HF)
set -u
W=${1:?workdir}; SEL=${2:-all}; [ "$SEL" = all ] && SEL=gemma,qwen4,gptoss; has() { [[ ",$SEL," == *",$1,"* ]]; }; K="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$W/m" "$W/out"
LOG="$W/out/box.log"; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
SRC_COMMIT=e920221a9dd5118b534e291dd652069cedc173a5      # r14.2 release source (b13171-mix-036ab38 assets)
REPACK_SHA_BASE=0f3ebd3f672661c9ac2d46653e8ecb3493dbd4ab5748f7c339159b4a0cf82233
REPACK_SHA_PATCHED=60a2635ce3df25c8b4d822bef6c0d082a91d808c4161f16310c4b9f75e9f57ce
J=${J:-$(nproc)}

# ---- 1. source + patch
if [ ! -x "$W/build/bin/llama-bench" ]; then
  # e920221 is a local commit (never pushed); the public r14.2 release source tarball equals it (except build-info / .gitignore)
  [ -s "$W/src.tgz" ] || curl -fsSL --retry 3 -o "$W/src.tgz" "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz" || { log "FAILED: source fetch"; exit 2; }
  echo "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2  $W/src.tgz" | sha256sum -c - || { log "FAILED: source tarball sha"; exit 2; }
  rm -rf "$W/src"; mkdir -p "$W/src"; tar -xzf "$W/src.tgz" -C "$W/src" --strip-components=1
  echo "$REPACK_SHA_BASE  $W/src/ggml/src/ggml-cpu/repack.cpp" | sha256sum -c - || { log "FAILED: base repack.cpp sha (not r14.2)"; exit 2; }
  (cd "$W/src" && patch -p1 < "$K/259-cpu-repack-mmid-gemm.patch") || { log "FAILED: patch"; exit 2; }
  echo "$REPACK_SHA_PATCHED  $W/src/ggml/src/ggml-cpu/repack.cpp" | sha256sum -c - || { log "FAILED: patched repack.cpp sha"; exit 2; }
  # native build on the box: same binary for every arm (the route is an env switch), so -march=native is fair here
  cmake -S "$W/src" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF > "$W/out/cmake.log" 2>&1 || { log "FAILED: cmake"; tail -20 "$W/out/cmake.log"; exit 2; }
  cmake --build "$W/build" -j "$J" --target llama-bench llama-perplexity llama-simple > "$W/out/build.log" 2>&1 || { log "FAILED: build"; tail -30 "$W/out/build.log"; exit 2; }
fi
grep -m1 -E 'GGML_AVX512|-march' "$W/build/CMakeCache.txt" > /dev/null; grep -E '^GGML_(NATIVE|AVX512|AVX2):' "$W/build/CMakeCache.txt" | tee -a "$LOG"

python3 -c "import numpy" 2>/dev/null || python3 -m pip install --user -q numpy 2>/dev/null || python3 -m pip install --user -q --break-system-packages numpy || { log "FAILED: numpy for summ259_unit.py"; exit 2; }

# ---- 2. unit gate on this ISA (route == repack dense gemm bit-for-bit; on9 split; thread-count determinism)
g++ -O2 -std=c++17 -I"$W/src/ggml/include" "$K/test_mmid_route.cpp" -o "$W/build/bin/test_mmid_route" -L"$W/build/bin" \
    -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$W/build/bin" || { log "FAILED: unit test compile"; exit 2; }
U="$W/out/unit/$(uname -m)"
for th in 1 4 7; do for a in off x1 on4 on9; do
  d="$U/${a}_t$th"; mkdir -p "$d"
  case $a in off) E="";; x1) E="GGML_CPU_REPACK_MMID_GEMM=1 GGML_CPU_REPACK_MMID_GEMM_MIN_ROWS=4";; on4) E="GGML_CPU_REPACK_MMID_GEMM=2 GGML_CPU_REPACK_MMID_GEMM_MIN_ROWS=4";; on9) E="GGML_CPU_REPACK_MMID_GEMM=2";; esac
  env $E "$W/build/bin/test_mmid_route" "$d" "$th" > "$d/cases.jsonl" 2> "$d/stderr.log" || { log "FAILED: unit $a t$th rc $?"; exit 4; }
done; done
python3 -I "$K/summ259_unit.py" "$W/out/unit" > "$W/out/unit_summary.txt" 2>&1; urc=$?
log "unit gate rc $urc: $(grep VERDICT "$W/out/unit_summary.txt")"
[ $urc -eq 0 ] || { log "FAILED: unit gate (route != repack dense numerics on this ISA); timing not run"; exit 4; }
rm -f "$U"/*/*.bin

# ---- 3. models (stable paths) + wikitext
hf_get() { [ -s "$W/m/$2" ] || { mkdir -p "$(dirname "$W/m/$2")"; curl -fsSL --retry 3 -o "$W/m/$2" "https://huggingface.co/$1/resolve/main/$2"; } || { log "FAILED: $1/$2"; exit 2; }; }
RAM=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo); log "RAM ${RAM} GiB, nproc $(nproc)"
MODELS=(); LEVELS=()
if has gemma; then
  hf_get unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
  MODELS+=("$W/m/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"); LEVELS+=(2)   # experts q4_K (q8_K activations) on x86
fi
if has qwen4; then
  if [ "$RAM" -ge 56 ]; then
    for i in 1 2; do hf_get unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000$i-of-00002.gguf; done
    MODELS+=("$W/m/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"); LEVELS+=(2)
  else
    log "NOT_RUN: RAM ${RAM} GiB < 56 for Qwen4"
  fi
fi
if has gptoss; then
  hf_get ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf   # experts mxfp4 (q8_0 activations): the exact level-1 leg
  MODELS+=("$W/m/gpt-oss-20b-MXFP4.gguf"); LEVELS+=(1)
fi
[ ${#MODELS[@]} -ge 1 ] || { log "NOT_RUN: no model"; exit 3; }
[ -s "$W/m/wiki.test.raw" ] || { curl -fsSL --retry 3 -o "$W/m/wikitext-2-raw-v1.zip" \
  https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && \
  python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read('wikitext-2-raw/wiki.test.raw'))" \
  "$W/m/wikitext-2-raw-v1.zip" "$W/m/wiki.test.raw"; }
# GGUF type census of the expert tensors (which repack layouts the route can reach on this ISA)
python3 -I - "${MODELS[@]}" > "$W/out/expert_types.txt" 2>&1 <<'EOF' || true
import sys, struct, collections
TYPES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',
         17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16',39:'MXFP4'}
def rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
def rstr(f): (n,) = rd(f, 'Q'); return f.read(n).decode('utf-8', 'replace')
def skip_val(f, t):
    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t in sz: f.read(sz[t]); return
    if t == 8: rstr(f); return
    if t == 9:
        (at, n) = rd(f, 'IQ')
        for _ in range(n): skip_val(f, at)
for p in sys.argv[1:]:
    with open(p, 'rb') as f:
        assert f.read(4) == b'GGUF'; rd(f, 'I'); (nt, nkv) = rd(f, 'QQ')
        for _ in range(nkv): rstr(f); (t,) = rd(f, 'I'); skip_val(f, t)
        c = collections.Counter()
        for _ in range(nt):
            name = rstr(f); (nd,) = rd(f, 'I'); rd(f, 'Q' * nd); (t,) = rd(f, 'I'); rd(f, 'Q')
            if '_exps' in name: c[(name.split('.')[-2], TYPES.get(t, t))] += 1
    print(p.rsplit('/', 1)[-1], dict(sorted(c.items())))
EOF
cat "$W/out/expert_types.txt" | tee -a "$LOG"

# ---- 4. let the build load settle, pre-warm the page cache
for i in $(seq 1 36); do l=$(awk '{print int($1)}' /proc/loadavg); [ "$l" -lt 2 ] && break; sleep 5; done; sleep 20
log "settled: loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
for M in "${MODELS[@]}"; do d=$(dirname "$M"); b=$(basename "$M" | sed 's/-00001-of-0000[0-9].gguf//; s/.gguf$//'); cat "$d/$b"*.gguf > /dev/null; done

# ---- 5. arms
rc=0
for i in "${!MODELS[@]}"; do
  G_LEVEL=${LEVELS[$i]} TEXT="$W/m/wiki.test.raw" PP=${PP:-512,2048,4096} bash "$K/run259.sh" "$W/build/bin" "$W/out" "${MODELS[$i]}" || rc=$?
done
python3 -I "$K/summ259.py" "$W/out" | tee "$W/out/summary.txt"
log "box259 done rc $rc"
exit $rc
