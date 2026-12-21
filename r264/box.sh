#!/bin/bash
# r264 pin gfx1151 leg (AMD CI Linux runner). Public inputs only: ggml-org llama.cpp b13559 tarball (sha256 checked) + the
# b13559 -> pin-rdna-sparse-fa-l3 (688cc45c) diff (sha256 checked), unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL (anonymous, sha256
# checked), wikitext test text. No token. HIP build for gfx1151 only.
# usage: bash box.sh WORKDIR corr|time
#   corr: test-backend-ops (FLASH_ATTN_EXT, TOP_K, ARGSORT, LIGHTNING_INDEXER, TOP_K_MASK) off vs on; llama-perplexity ub 4 KLD
#         on vs off; debug build per-call error vs f32 reference (GGML_HIP_FA_DEBUG_CMP).
#   time: qbench Studio Qwen4 MTP3 argv, arms S / ON / S_aa, ROUNDS rotated rounds, d0 / d16k / d64k.
set -u
W=${1:?workdir}; MODE=${2:?corr|time}; K="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$W/out" "$W/m" "$W/bin"; O=$W/out
LOG=$O/box.log; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN GH_TOKEN GITHUB_TOKEN
J=$(nproc)
TGZ_SHA=ec0c7b0c596143c8f2d897602a6666e67e99eeaafaa0e10181e3662d0b69ff8d
FULL_SHA=b2506946dccebd44b87b470aa25410ab2b8da63af75a0ad14dc5f6a01032c844
CHG_SHA=f43948dfec32a93451cb1c02fa323f4537e955d4b6887a44e99b4f869b873913
DBG_SHA=2ceba5ed61a0cc989867e0cae7ef1eec441d09d9deac7e9b281b2dbbc8c290f4
FATTN_HEAD=5fdabec97188fd6a997d9403f28fc8e0739e9c3cd5acea9694c1a66c80825670
M1=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf; M1S=df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6
M2=Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf; M2S=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
shachk() { echo "$1  $2" | sha256sum -c --quiet - || { log "FAILED: sha $2"; exit 2; }; }
log "box start mode $MODE host $(hostname) runner ${RUNNER_NAME:-?} nproc $J mem $(free -g | awk '/Mem/{print $2}')G"

# ---- 0. model download in the background (anonymous)
dl() {
  local f=$1 s=$2
  curl -fsSL --retry 5 --retry-all-errors -o "$W/m/$f" "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/$f" || { echo "DLFAIL $f" > "$W/m/$f.status"; return; }
  echo "$s  $W/m/$f" | sha256sum -c --quiet - && echo OK > "$W/m/$f.status" || echo "SHAFAIL $f" > "$W/m/$f.status"
}
( t0=$(date +%s); dl $M1 $M1S & dl $M2 $M2S & wait; echo "models done $(( $(date +%s)-t0 ))s: $(cat "$W/m/"*.status | tr '\n' ' ')" >> "$O/download.log" ) &
DLPID=$!

# ---- 1. source: b13559 + full diff
cp "$K/r264pin_b13559_full.diff" "$K/r264pin_change.diff" "$K/fattn_dbg_newbase.diff" "$O/"
shachk $FULL_SHA "$K/r264pin_b13559_full.diff"; shachk $CHG_SHA "$K/r264pin_change.diff"; shachk $DBG_SHA "$K/fattn_dbg_newbase.diff"
curl -fsSL --retry 3 -o "$W/src.tgz" https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13559.tar.gz || { log "FAILED: source fetch"; exit 2; }
shachk $TGZ_SHA "$W/src.tgz"
mkdir -p "$W/s"; tar -xzf "$W/src.tgz" -C "$W/s" --strip-components=1
(cd "$W/s" && patch -p1 -s < "$K/r264pin_b13559_full.diff") || { log "FAILED: full diff"; exit 2; }
shachk $FATTN_HEAD "$W/s/ggml/src/ggml-cuda/fattn.cu"
log "source ok: b13559 $TGZ_SHA + full diff $FULL_SHA (fattn.cu = head)"

# ---- 2. ROCm toolchain: host /opt/rocm when complete, else TheRock 7.13.0 gfx1151 wheels from repo.amd.com
python3 -m venv "$W/rv" && "$W/rv/bin/pip" install -q cmake ninja > "$O/pip_tools.log" 2>&1 || log "pip cmake/ninja failed (using host cmake): $(tail -2 "$O/pip_tools.log")"
export PATH=$W/rv/bin:$PATH
ROOT=""
for r in /opt/rocm; do
  if [ -f $r/lib/cmake/hip/hip-config.cmake ] && { [ -x $r/lib/llvm/bin/clang ] || [ -x $r/llvm/bin/clang ]; } && [ -f $r/lib/cmake/hipblas/hipblas-config.cmake ]; then ROOT=$(readlink -f $r); fi
done
if [ -n "$ROOT" ]; then TC="host $ROOT $(cat $ROOT/.info/version 2>/dev/null)"
else
  PIP_EXTRA_INDEX_URL= PIP_INDEX_URL= "$W/rv/bin/pip" install --index-url https://repo.amd.com/rocm/whl/gfx1151/ --extra-index-url https://pypi.org/simple \
      "rocm[libraries,devel]==7.13.0" > "$O/pip_rocm.log" 2>&1 || { log "FAILED: rocm sdk pip $(tail -5 "$O/pip_rocm.log")"; exit 2; }
  "$W/rv/bin/rocm-sdk" init >> "$O/pip_rocm.log" 2>&1
  ROOT=$("$W/rv/bin/rocm-sdk" path --root); TC="therock-pip 7.13.0 $ROOT"
fi
CL=$ROOT/lib/llvm/bin/clang; [ -x "$CL" ] || CL=$ROOT/llvm/bin/clang
export ROCM_PATH=$ROOT HIP_PATH=$ROOT PATH=$ROOT/bin:$PATH
LDU=$ROOT/lib:$ROOT/lib/llvm/lib
log "toolchain: $TC clang $($CL --version | head -1)"

# ---- 3. build (gfx1151 only), static, then (corr) the debug llama-perplexity from the same tree + fattn_dbg_newbase.diff
TG="llama-server"; [ "$MODE" = corr ] && TG="test-backend-ops llama-perplexity llama-completion llama-server"; { [ "$MODE" = iso ] || [ "$MODE" = ref ]; } && TG="llama-perplexity"
t0=$(date +%s)
HIPCXX=$CL cmake -S "$W/s" -B "$W/b" -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON -DCMAKE_PREFIX_PATH="$ROOT" > "$O/cmake.log" 2>&1 || { log "FAILED: cmake $(tail -20 "$O/cmake.log")"; exit 2; }
cmake --build "$W/b" -j "$J" --target $TG > "$O/build.log" 2>&1 || { log "FAILED: build"; tail -40 "$O/build.log" | tee -a "$LOG"; exit 2; }
mkdir -p "$W/bin/clean"; for t in $TG; do cp "$W/b/bin/$t" "$W/bin/clean/"; done
log "build clean ok $(( $(date +%s)-t0 ))s: $TG"
if [ "$MODE" = corr ] || [ "$MODE" = ref ]; then
  cp "$W/s/ggml/src/ggml-cuda/fattn.cu" "$W/fattn.cu.clean"
  patch "$W/s/ggml/src/ggml-cuda/fattn.cu" < "$K/fattn_dbg_newbase.diff" > /dev/null || { log "FAILED: dbg diff"; exit 2; }
  cmake --build "$W/b" -j "$J" --target llama-perplexity > "$O/build_dbg.log" 2>&1 && { mkdir -p "$W/bin/dbg"; cp "$W/b/bin/llama-perplexity" "$W/bin/dbg/"; log "build dbg ok"; } || log "debug build FAILED (cmp skipped): $(tail -5 "$O/build_dbg.log")"
  cp "$W/fattn.cu.clean" "$W/s/ggml/src/ggml-cuda/fattn.cu"
fi
sha256sum "$W"/bin/*/* | tee "$O/bins_sha.txt"
export LD_LIBRARY_PATH=$LDU
"$W/bin/clean/llama-server" --list-devices > "$O/devices.txt" 2>&1; cat "$O/devices.txt" | tee -a "$LOG"
ON_ENV="GGML_HIP_TOPK_INDEXER_FUSED=1 GGML_HIP_FA_TILE_SPARSE_RDNA=3"

# ---- 4. corr: test-backend-ops off vs on
if [ "$MODE" = corr ]; then
  mkdir -p "$O/tbo"
  for op in FLASH_ATTN_EXT TOP_K ARGSORT LIGHTNING_INDEXER TOP_K_MASK; do
    for arm in off on; do
      E=""; [ $arm = on ] && E=$ON_ENV
      t0=$(date +%s)
      env $E timeout 1500 "$W/bin/clean/test-backend-ops" test -b ROCm0 -o $op > "$O/tbo/tbo_${op}_$arm.log" 2>&1; rc=$?
      echo "RC $rc" >> "$O/tbo/tbo_${op}_$arm.log"
      log "tbo $op $arm rc $rc $(( $(date +%s)-t0 ))s: $(grep -E 'tests passed' "$O/tbo/tbo_${op}_$arm.log" | tail -1) fails $(grep -c 'FAIL' "$O/tbo/tbo_${op}_$arm.log") eng sparse $(grep -c 'sparse gather engaged' "$O/tbo/tbo_${op}_$arm.log") f32 $(grep -c 'f32 accumulation engaged' "$O/tbo/tbo_${op}_$arm.log") five $(grep -c 'five launches engaged' "$O/tbo/tbo_${op}_$arm.log")"
    done
  done
fi

# ---- 5. models
wait $DLPID; cat "$O/download.log" | tee -a "$LOG"
for f in $M1 $M2; do [ "$(cat "$W/m/$f.status" 2>/dev/null)" = OK ] || { log "FAILED: model $f $(cat "$W/m/$f.status" 2>/dev/null)"; python3 "$K/summ_amd.py" "$O" | tee "$O/summary.txt"; exit 3; }; done
MODEL=$W/m/$M1
cat "$W/m/"*.gguf > /dev/null

# ---- 6. corr: perplexity ub 4 (every ubatch a 4-query batch) OFF base, ON vs OFF KLD, debug per-call cmp (ON)
if [ "$MODE" = corr ] || [ "$MODE" = iso ]; then
  mkdir -p "$O/ppl" "$W/kl"
  PPL="-m $MODEL -f $K/wiki.test.raw -c 16384 --chunks 1 -fa on -ngl -1 --fit off --load-mode none -b 512 -ub 4 -t 16"
  pr() { local n=$1; shift; local t0=$(date +%s); env "$@" timeout ${PTO:-1500} $PPLBIN $PPL $PX > "$O/ppl/$n.log" 2>&1; local rc=$?; echo "RC $rc" >> "$O/ppl/$n.log"
         log "ppl $n rc $rc $(( $(date +%s)-t0 ))s | $(grep -E 'Final estimate|Mean +KLD|Maximum KLD|99.9% +KLD|Same top p' "$O/ppl/$n.log" | tr -s ' ' | tr '\n' ' ') | sparse $(grep -c 'sparse gather engaged' "$O/ppl/$n.log") f32 $(grep -c 'f32 accumulation engaged' "$O/ppl/$n.log") five $(grep -c 'five launches engaged' "$O/ppl/$n.log")"; }
  PPLBIN=$W/bin/clean/llama-perplexity
  PX="--kl-divergence-base $W/kl/off.kld"; pr off_base X=0
  PX="--kl-divergence-base $W/kl/off.kld --kl-divergence"; pr on_vs_off GGML_HIP_TOPK_INDEXER_FUSED=1 GGML_HIP_FA_TILE_SPARSE_RDNA=3
  if [ "$MODE" = iso ]; then
    pr fused_vs_off GGML_HIP_TOPK_INDEXER_FUSED=1
    pr rdna3_vs_off GGML_HIP_FA_TILE_SPARSE_RDNA=3
    PX="--kl-divergence-base $W/kl/on.kld"; pr on_base GGML_HIP_TOPK_INDEXER_FUSED=1 GGML_HIP_FA_TILE_SPARSE_RDNA=3
    PX="--kl-divergence-base $W/kl/on.kld --kl-divergence"; pr onaa_vs_on GGML_HIP_TOPK_INDEXER_FUSED=1 GGML_HIP_FA_TILE_SPARSE_RDNA=3
  else
    PX="--kl-divergence-base $W/kl/off.kld --kl-divergence"; pr offaa_vs_off X=0
  fi
  rm -f "$W/kl/off.kld" "$W/kl/on.kld"
  if [ -x "$W/bin/dbg/llama-perplexity" ]; then
    PPLBIN=$W/bin/dbg/llama-perplexity; PX=""
    PTO=1800 pr cmp_on GGML_CUDA_DISABLE_GRAPHS=1 GGML_HIP_FA_DEBUG_CMP=100000000 GGML_HIP_TOPK_INDEXER_FUSED=1 GGML_HIP_FA_TILE_SPARSE_RDNA=3
    python3 "$K/cmpsum.py" "$O/ppl/cmp_on.log" | tee "$O/cmpsum_on.txt" | tee -a "$LOG"
  fi
fi

# ---- 6b. ref: KLD of OFF / F32 tile / fused / ON against the f32 exact-attention reference (debug GGML_HIP_FA_DEBUG_REF=4 on every
#      QSA node of 1-4 queries), and per-call error of the OFF path (stock f16 sparse tile) vs the reference
if [ "$MODE" = ref ]; then
  mkdir -p "$O/ppl" "$W/kl"
  PPL="-m $MODEL -f $K/wiki.test.raw -c 16384 --chunks 1 -fa on -ngl -1 --fit off --load-mode none -b 512 -ub 4 -t 16"
  pr() { local n=$1; shift; local t0=$(date +%s); env "$@" timeout ${PTO:-1500} $PPLBIN $PPL $PX > "$O/ppl/$n.log" 2>&1; local rc=$?; echo "RC $rc" >> "$O/ppl/$n.log"
         log "ppl $n rc $rc $(( $(date +%s)-t0 ))s | $(grep -E 'Final estimate|Mean +KLD|Maximum KLD|99.9% +KLD|Same top p' "$O/ppl/$n.log" | tr -s ' ' | tr '\n' ' ') | sparse $(grep -c 'sparse gather engaged' "$O/ppl/$n.log") f32 $(grep -c 'f32 accumulation engaged' "$O/ppl/$n.log") five $(grep -c 'five launches engaged' "$O/ppl/$n.log") ref $(grep -c 'FA_DEBUG_REF engaged' "$O/ppl/$n.log")"; }
  if [ -x "$W/bin/dbg/llama-perplexity" ]; then
    PPLBIN=$W/bin/dbg/llama-perplexity
    PX="--kl-divergence-base $W/kl/ref.kld"; pr ref_base GGML_HIP_FA_DEBUG_REF=4
    PX=""; PTO=1800 pr cmp_off GGML_CUDA_DISABLE_GRAPHS=1 GGML_HIP_FA_DEBUG_CMP=100000000
    python3 "$K/cmpsum.py" "$O/ppl/cmp_off.log" | tee "$O/cmpsum_off.txt" | tee -a "$LOG"
    PPLBIN=$W/bin/clean/llama-perplexity; PX="--kl-divergence-base $W/kl/ref.kld --kl-divergence"
    pr off_vs_ref X=0
    pr f32_vs_ref GGML_HIP_FA_TILE_SPARSE_RDNA=3
    pr on_vs_ref GGML_HIP_TOPK_INDEXER_FUSED=1 GGML_HIP_FA_TILE_SPARSE_RDNA=3
    rm -f "$W/kl/ref.kld"
  else log "FAILED: no debug build"; fi
fi

# ---- 7. time: qbench
if [ "$MODE" = time ]; then
  for i in $(seq 1 36); do l=$(awk '{print int($1)}' /proc/loadavg); [ "$l" -lt 2 ] && break; sleep 5; done
  log "settled: loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  python3 "$K/mkplan_amd.py" "$K/plan_q4src.json" "$W/bin/clean/llama-server" "$MODEL" "$LDU" "$K/prompts.json" "$W/plan.json" "${ROUNDS:-3}" > "$O/plans.txt" 2>&1 || { log "mkplan failed $(tail -3 "$O/plans.txt")"; exit 3; }
  cp "$W/plan.json" "$O/plan.json"
  log "qbench start rounds ${ROUNDS:-3} scen ${SCEN:-d0,d16k,d64k}"
  PATH=$K:$PATH QB_NO_GPU_GUARD=1 python3 -u "$K/qbench.py" run "$W/plan.json" "$O/qb" --rounds "${ROUNDS:-3}" --scen "${SCEN:-d0,d16k,d64k}" > "$O/qbench.log" 2>&1
  log "qbench: $(tail -1 "$O/qbench.log")"
  python3 - "$O/qb/rows.jsonl" > "$O/qb/rows_notext.jsonl" <<'PY'
import json, sys
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l); r.pop("text", None); print(json.dumps(r))
PY
fi
python3 "$K/summ_amd.py" "$O" | tee "$O/summary.txt" | tee -a "$LOG"
log "box done"
