#!/bin/bash
# r305 gfx1151 leg: HIP kv_rows flash attention switch on b13559 + row 264 pin. Public inputs only, sha checked, no token.
# usage: bash box.sh WORKDIR corr|time
set -u
W=${1:?workdir}; MODE=${2:?corr|time}; K="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$W/out" "$W/m" "$W/bin"; O=$W/out
LOG=$O/box.log; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN GH_TOKEN GITHUB_TOKEN
J=$(nproc)
TGZ_SHA=ec0c7b0c596143c8f2d897602a6666e67e99eeaafaa0e10181e3662d0b69ff8d
FULL_SHA=eebc03aa831e942bbb5eaf7ffa737691e6ecdda04940143e0172eac5b6b31c19
DBG_SHA=874ca8d162f7cb6d4e1bff8484ee287af87e7ef004076400998077ff5ed7e832
FATTN_HEAD=c7a7c5abbde6ab5f95b172ca54490b5501b6a55fb2ce2089f33e361a4f934f17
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
shachk $FULL_SHA "$K/full.diff"; shachk $DBG_SHA "$K/dbg.diff"
curl -fsSL --retry 3 -o "$W/src.tgz" https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13559.tar.gz || { log "FAILED: source fetch"; exit 2; }
shachk $TGZ_SHA "$W/src.tgz"
mkdir -p "$W/s"; tar -xzf "$W/src.tgz" -C "$W/s" --strip-components=1
(cd "$W/s" && patch -p1 -s < "$K/full.diff") || { log "FAILED: full diff"; exit 2; }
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

# ---- 3. build (gfx1151 only), static, then (corr) the debug llama-perplexity from the same tree + dbg.diff
TG="llama-server"; [ "$MODE" = corr ] && TG="test-backend-ops llama-perplexity"; { [ "$MODE" = iso ] || [ "$MODE" = ref ]; } && TG="llama-perplexity"
t0=$(date +%s)
HIPCXX=$CL cmake -S "$W/s" -B "$W/b" -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON -DCMAKE_PREFIX_PATH="$ROOT" > "$O/cmake.log" 2>&1 || { log "FAILED: cmake $(tail -20 "$O/cmake.log")"; exit 2; }
cmake --build "$W/b" -j "$J" --target $TG > "$O/build.log" 2>&1 || { log "FAILED: build"; tail -40 "$O/build.log" | tee -a "$LOG"; exit 2; }
mkdir -p "$W/bin/clean"; for t in $TG; do cp "$W/b/bin/$t" "$W/bin/clean/"; done
log "build clean ok $(( $(date +%s)-t0 ))s: $TG"
if [ "$MODE" = corr ] || [ "$MODE" = ref ]; then
  cp "$W/s/ggml/src/ggml-cuda/fattn.cu" "$W/fattn.cu.clean"
  patch "$W/s/ggml/src/ggml-cuda/fattn.cu" < "$K/dbg.diff" > /dev/null || { log "FAILED: dbg diff"; exit 2; }
  cmake --build "$W/b" -j "$J" --target llama-perplexity > "$O/build_dbg.log" 2>&1 && { mkdir -p "$W/bin/dbg"; cp "$W/b/bin/llama-perplexity" "$W/bin/dbg/"; log "build dbg ok"; } || log "debug build FAILED (cmp skipped): $(tail -5 "$O/build_dbg.log")"
  cp "$W/fattn.cu.clean" "$W/s/ggml/src/ggml-cuda/fattn.cu"
fi
sha256sum "$W"/bin/*/* | tee "$O/bins_sha.txt"
export LD_LIBRARY_PATH=$LDU
"$W/bin/clean/llama-server" --list-devices > "$O/devices.txt" 2>&1; cat "$O/devices.txt" | tee -a "$LOG"
P264="GGML_HIP_TOPK_INDEXER_FUSED=1 GGML_HIP_FA_TILE_SPARSE_RDNA=3"

# ---- 4. corr: test-backend-ops off, level 1 (must stay off on RDNA3), level 2
if [ "$MODE" = corr ]; then
  for lv in 0 1 2; do
    f=$O/tbo_l$lv.log; t0=$(date +%s)
    GGML_HIP_FA_KV_ROWS=$lv timeout 1500 "$W/bin/clean/test-backend-ops" test -b ROCm0 -o FLASH_ATTN_EXT > "$f" 2>&1; rc=$?
    log "tbo level $lv rc $rc $(( $(date +%s)-t0 ))s: $(grep 'tests passed' "$f" | tail -1) fails $(grep -c 'FAIL' "$f") kv_rows eng $(grep -c 'over kv_rows engaged' "$f") kv_rows cases ok $(sed 's/\x1b\[[0-9;]*m//g' "$f" | grep 'n_cells=' | grep -c 'OK$') notsup $(sed 's/\x1b\[[0-9;]*m//g' "$f" | grep 'n_cells=' | grep -c 'not supported')"
  done
fi

# ---- 5. models
wait $DLPID; cat "$O/download.log" | tee -a "$LOG"
for f in $M1 $M2; do [ "$(cat "$W/m/$f.status" 2>/dev/null)" = OK ] || { log "FAILED: model $f $(cat "$W/m/$f.status" 2>/dev/null)"; exit 3; }; done
MODEL=$W/m/$M1
cat "$W/m/"*.gguf > /dev/null

# ---- 6. corr: per-call error vs an f32 reference, KLD vs the f32 reference run
if [ "$MODE" = corr ]; then
  mkdir -p "$O/ppl" "$W/kl"
  pr() { local n=$1 b=$2 ub=$3 x=$4; shift 4; local t0=$(date +%s) f="$O/ppl/$n.log"
         env "$@" timeout 1500 "$W/bin/$b/llama-perplexity" -m "$MODEL" -f "$K/wiki.test.raw" -c 16384 --chunks 1 -fa on -ngl -1 --fit off --load-mode none -b 512 -ub $ub -t 16 $x > "$f" 2>&1; local rc=$?
         log "ppl $n rc $rc $(( $(date +%s)-t0 ))s | $(grep -E 'Final estimate|Mean +KLD|Maximum KLD|Same top p' "$f" | tr -s ' ' | tr '\n' ' ') | kv_rows $(grep -c 'over kv_rows engaged' "$f") f32 $(grep -c 'f32 accumulation engaged' "$f") ref $(grep -c 'FA_DEBUG_REF engaged' "$f")"; }
  C="GGML_CUDA_DISABLE_GRAPHS=1 GGML_HIP_FA_DEBUG_CMP=6000 GGML_HIP_FA_DEBUG_CMPQ=512"
  for ub in 4 512; do
    pr cmp_S_ub$ub dbg $ub "" $C; python3 "$K/cmpsum.py" "$O/ppl/cmp_S_ub$ub.log" | tee -a "$LOG"
    pr cmp_KR_ub$ub dbg $ub "" $C GGML_HIP_FA_KV_ROWS=2; python3 "$K/cmpsum.py" "$O/ppl/cmp_KR_ub$ub.log" | tee -a "$LOG"
    B="--kl-divergence-base $W/kl/ref.kld"
    pr kld_ref_ub$ub dbg $ub "$B" GGML_HIP_FA_DEBUG_REF=512
    pr kld_S_ub$ub clean $ub "$B --kl-divergence" X=0
    pr kld_KR_ub$ub clean $ub "$B --kl-divergence" GGML_HIP_FA_KV_ROWS=2
    pr kld_P264_ub$ub clean $ub "$B --kl-divergence" $P264
    rm -f "$W/kl/ref.kld"
  done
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
[ "$MODE" = time ] && python3 "$K/summ.py" "$O/qb" | tee "$O/summary.txt" | tee -a "$LOG"
log "box done"
