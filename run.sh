#!/usr/bin/env bash
# llama.cpp PR 251 on gfx1151 HIP: --moe-cache-mib auto load mode, mmap (H = aac75bae2) vs no-mmap (F = H + auto uses the fitted size for the load-mode decision),
# plus H with a hand-sized cache X = the budget auto picked. -cmoe -fa on, same -fitt cap in every arm. 3 reps, cold and warm.
# `run.sh setup` builds and downloads, `run.sh bench` runs the cells.
set -u
W="$RUNNER_TEMP/work"; OUT="$W/out"; M="$W/models"
mkdir -p "$OUT" "$W/tmp" "$M"; export TMPDIR="$W/tmp"
[ -f "$W/t0" ] || date +%s >"$W/t0"; T0=$(cat "$W/t0")
log() { echo "[$(( ($(date +%s) - T0) / 60 ))m] $*" | tee -a "$OUT/progress.txt"; }

H_SHA=aac75bae2
REPO=unsloth/Qwen3.6-35B-A3B-GGUF
FILE=Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf
MODEL="$M/$FILE"
CACHE_TARGET_MIB=4096   # -fitt is set so auto lands near this budget: most experts stay host-side
COMMON_ARGS=(-cmoe -fa on -c 8192 -ub 2048 --fit on)

if [ "${1:-}" = setup ]; then
  python3 -m venv "$W/venv"; . "$W/venv/bin/activate"; pip -q install cmake ninja >"$OUT/pip-tools.log" 2>&1
  ( t=$(date +%s)
    for base in "${HF_ENDPOINT:-https://huggingface.co}" https://huggingface.co; do
      curl -fsSL --retry 5 -C - "$base/$REPO/resolve/main/$FILE" -o "$MODEL" && { touch "$MODEL.done"; break; }
    done
    log "download $( [ -f "$MODEL.done" ] && echo ok || echo FAILED ) $(stat -c %s "$MODEL" 2>/dev/null) bytes in $(( $(date +%s) - t ))s" ) >"$OUT/download.log" 2>&1 &
  echo $! >"$W/dl.pid"; disown
  ROCM=$(readlink -f /opt/rocm); export ROCM_PATH="$ROCM" HIP_PATH="$ROCM" PATH="$ROCM/bin:$PATH"
  export HIPCXX="$(hipconfig -l)/clang"; log "ROCm $ROCM HIP $(hipconfig --version)"
  R="$W/llama.cpp"; git init -q "$R"
  git -C "$R" fetch -q --depth 20 https://github.com/LeoBorcherding/llama.cpp night-shift-tester/251
  git -C "$R" worktree add -q --detach "$W/src-H" "$H_SHA" || { log "MISSING $H_SHA"; exit 1; }
  git -C "$R" worktree add -q --detach "$W/src-F" "$H_SHA"
  OLD='params.moe_cache_size = std::min(params.moe_cache_size, cparams.moe_cache_size);'
  NEW='params.moe_cache_size = params.moe_cache_auto ? cparams.moe_cache_size : std::min(params.moe_cache_size, cparams.moe_cache_size);'
  [ "$(grep -cF "$OLD" "$W/src-F/common/common.cpp")" = 1 ] || { log "FIX anchor not found once in common.cpp"; exit 1; }
  sed -i "s|$OLD|$NEW|" "$W/src-F/common/common.cpp"
  git -C "$W/src-F" diff | tee "$OUT/fix.diff"
  echo hip >"$W/backend"
  for t in H F; do
    s=$(date +%s)
    if ! { cmake -S "$W/src-$t" -B "$W/build-$t" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 \
             -DAMDGPU_TARGETS=gfx1151 -DCMAKE_PREFIX_PATH="$ROCM" -DLLAMA_CURL=OFF >"$OUT/build-$t.log" 2>&1 &&
           cmake --build "$W/build-$t" --target llama-server llama-fit-params -j "$(nproc)" >>"$OUT/build-$t.log" 2>&1; }; then
      log "HIP build FAILED $t, trying Vulkan"; tail -30 "$OUT/build-$t.log"; echo vulkan >"$W/backend"; rm -rf "$W/build-$t"
      cmake -S "$W/src-$t" -B "$W/build-$t" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_CURL=OFF >>"$OUT/build-$t.log" 2>&1 &&
      cmake --build "$W/build-$t" --target llama-server llama-fit-params -j "$(nproc)" >>"$OUT/build-$t.log" 2>&1 ||
        { log "Vulkan build FAILED $t"; tail -40 "$OUT/build-$t.log"; exit 1; }
    fi
    log "built $t ($(cat "$W/backend")) in $(( $(date +%s) - s ))s"
  done
  printf "arm\trep\tstart\tload_s\tttft_s\tmode\tpp_n\tpp_tok_s\ttg_n\ttg_tok_s\tmd5\tvmhwm_mib\trss_anon_mib\trss_file_mib\tgpu_peak_mib\tbudget_mib\tcache_mib\tpage_cache_before\tstatus\n" >"$OUT/summary.tsv"
  exit 0
fi

# ---------------- bench ----------------
. "$W/venv/bin/activate"
ROCM=$(readlink -f /opt/rocm); export PATH="$ROCM/bin:$PATH"
PORT=18252
while [ ! -f "$MODEL.done" ] && kill -0 "$(cat "$W/dl.pid")" 2>/dev/null; do sleep 5; done
[ -f "$MODEL.done" ] || { log "model download failed"; cat "$OUT/download.log"; exit 1; }
free -m | tee -a "$OUT/progress.txt"

GPUMEM=""; for d in /sys/class/drm/card[0-9]*; do case "$(basename $d)" in *-*) continue;; esac
  [ -r $d/device/mem_info_gtt_used ] && { GPUMEM=$d/device; break; }; done
gpu_used() { [ -n "$GPUMEM" ] && echo $(( ($(cat $GPUMEM/mem_info_gtt_used) + $(cat $GPUMEM/mem_info_vram_used)) / 1048576 )) || echo 0; }
log "gpu counters: ${GPUMEM:-none} ($(gpu_used) MiB used now)"

drop_cache() {  # root drop if allowed, else fadvise DONTNEED on the model file (works for an unmapped file)
  sync
  if sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null; then echo root; return; fi
  python3 -c "import os,sys
fd=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)" "$MODEL" && echo fadvise
}
resident() { fincore -b -n -o RES "$MODEL" 2>/dev/null | awk '{printf "%.0f%%", 100*$1/'"$(stat -c %s "$MODEL")"'}'; }

# fixed 2048-token prompt and a 256-token greedy decode request
python3 - "$W" <<'EOF'
import json, sys
w = sys.argv[1]
parts = [f"Record {i}: the warehouse in district {i % 17} shipped {i * 37 % 1000} crates of item {i * 13 % 211} on day {i % 29 + 1}." for i in range(1, 160)]
open(f"{w}/pp.txt", "w").write("Summarize the shipping log below.\n" + " ".join(parts) + "\nSummary:")
json.dump({"prompt": "Write a long story about a lighthouse keeper.", "n_predict": 256, "ignore_eos": True, "temperature": 0,
           "top_k": 1, "seed": 42, "cache_prompt": False}, open(f"{w}/tg.json", "w"))
EOF

# FITT: one -fitt for every arm, sized from H's own auto budget at the default margin
calib() { "$W/build-H/bin/llama-fit-params" -m "$MODEL" "${COMMON_ARGS[@]}" --moe-cache-mib auto "$@" 2>&1; }
calib >"$OUT/calib-default.log"
B0=$(grep -oE 'cache budget [0-9]+ MiB' "$OUT/calib-default.log" | tail -1 | grep -oE '[0-9]+')
if [ -n "$B0" ] && [ "$B0" -gt "$CACHE_TARGET_MIB" ]; then FITT=$(( 1024 + B0 - CACHE_TARGET_MIB )); else FITT=1024; fi
calib -fitt "$FITT" >"$OUT/calib-capped.log"
B1=$(grep -oE 'cache budget [0-9]+ MiB' "$OUT/calib-capped.log" | tail -1 | grep -oE '[0-9]+')
log "calibration: default-margin budget ${B0:-?} MiB, -fitt $FITT -> budget ${B1:-?} MiB"
X=""   # set from H rep 1's server log

cell() {  # cell <arm> <rep> <start> <tree> <args...>
  local arm=$1 rep=$2 start=$3 tree=$4; shift 4
  local tag="$arm-r$rep-$start" d="$OUT/cells/$arm-r$rep-$start"; local lg="$d/server.log"; mkdir -p "$d"
  local how=""; [ "$start" = cold ] && how=$(drop_cache)
  local res=$(resident)
  log "cell $tag ($how, model ${res} in page cache): $*"
  local g0=$(gpu_used) gpk=0 t0=$(date +%s.%N)
  "$W/build-$tree/bin/llama-server" -m "$MODEL" "${COMMON_ARGS[@]}" -fitt "$FITT" "$@" --host 127.0.0.1 --port $PORT >"$lg" 2>&1 &
  local pid=$! ok=0
  ( while kill -0 $pid 2>/dev/null; do echo $(gpu_used); sleep 0.5; done ) >"$d/gpu.txt" &
  local mon=$!
  for _ in $(seq 1 3600); do
    kill -0 $pid 2>/dev/null || break
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { ok=1; break; }
    sleep 0.25
  done
  local load=$(python3 -c "import time;print(round(time.time()-$t0,1))") ttft="" ppn="" pps="" tgn="" tgs="" md5=""
  if [ $ok = 1 ]; then
    python3 - "$W" "$PORT" "$d" <<'EOF'
import json, sys, urllib.request
w, port, d = sys.argv[1:]
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1800))
toks = post("/tokenize", {"content": open(f"{w}/pp.txt").read(), "add_special": True})["tokens"][:2048]
assert len(toks) == 2048, len(toks)
pp = {"prompt": toks, "n_predict": 1, "cache_prompt": False, "temperature": 0}
json.dump(post("/completion", pp), open(f"{d}/pp1.json", "w"))
open(f"{d}/ttft_at", "w").write(__import__("time").time().__repr__())
json.dump(post("/completion", pp), open(f"{d}/pp2.json", "w"))
json.dump(post("/completion", json.load(open(f"{w}/tg.json"))), open(f"{d}/tg.json", "w"))
EOF
    ttft=$(python3 -c "print(round(float(open('$d/ttft_at').read())-$t0,1))" 2>/dev/null)
    read -r ppn pps tgn tgs md5 < <(python3 - "$d" <<'EOF'
import hashlib, json, sys
d = sys.argv[1]
try:
    p = json.load(open(f"{d}/pp2.json"))["timings"]; t = json.load(open(f"{d}/tg.json"))
    print(p["prompt_n"], round(p["prompt_per_second"], 1), t["timings"]["predicted_n"], round(t["timings"]["predicted_per_second"], 2),
          hashlib.md5(t["content"].encode()).hexdigest()[:12])
except Exception as e:
    print("NA NA NA NA NA")
EOF
)
  fi
  local hwm=$(awk '/VmHWM/{print int($2/1024)}' /proc/$pid/status 2>/dev/null)
  local ranon=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status 2>/dev/null)
  local rfile=$(awk '/RssFile/{print int($2/1024)}' /proc/$pid/status 2>/dev/null)
  kill -INT $pid 2>/dev/null; for _ in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; echo "exit=$?" >>"$lg"; wait $mon 2>/dev/null
  gpk=$(sort -n "$d/gpu.txt" | tail -1); gpk=$(( ${gpk:-0} - g0 ))
  local mode=$(grep -qE 'load without mmap' "$lg" && echo no-mmap || { grep -qiE 'mmap' "$lg" && echo mmap || echo default-mmap; })
  local budget=$(grep -oE 'cache budget [0-9]+ MiB' "$lg" | tail -1 | grep -oE '[0-9]+')
  local cache=$(grep -oE 'MoE cache size =\s*[0-9.]+ MiB' "$lg" | tail -1 | grep -oE '[0-9.]+')
  grep -iE 'mmap|MoE cache|cache budget|moe cache auto|model buffer size|projected to use|load time|failed|out of memory' "$lg" >"$d/grep.txt"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$arm" "$rep" "$start" "$load" "$ttft" "$mode" \
    "$ppn" "$pps" "$tgn" "$tgs" "$md5" "$hwm" "$ranon" "$rfile" "$gpk" "$budget" "$cache" "$res" "$([ $ok = 1 ] && echo ok || echo server-down)" >>"$OUT/summary.tsv"
  [ $ok = 1 ] || tail -30 "$lg" >>"$OUT/progress.txt"
  [ -n "$X" ] || { [ "$arm" = H-auto ] && X=$budget && log "X (H auto budget) = ${X:-unparsed} MiB"; }
}

for rep in 1 2 3; do
  for start in cold warm; do
    cell H-auto "$rep" "$start" H --moe-cache-mib auto
    cell F-auto "$rep" "$start" F --moe-cache-mib auto
    if [ -n "$X" ]; then cell H-fixedX "$rep" "$start" H --moe-cache-mib "$X"; fi
  done
done
column -t -s $'\t' "$OUT/summary.tsv" | tee -a "$OUT/progress.txt"
python3 - "$OUT/summary.tsv" <<'EOF' | tee -a "$OUT/progress.txt"
import csv, statistics as st, sys
rows = [r for r in csv.DictReader(open(sys.argv[1]), delimiter="\t") if r["status"] == "ok"]
cols = ["load_s", "ttft_s", "pp_tok_s", "tg_tok_s", "vmhwm_mib", "rss_anon_mib", "rss_file_mib", "gpu_peak_mib"]
print("arm start n mode md5 " + " ".join(f"median_{c}" for c in cols))
for arm in dict.fromkeys(r["arm"] for r in rows):
    for start in ("cold", "warm"):
        g = [r for r in rows if r["arm"] == arm and r["start"] == start]
        if not g: continue
        med = lambda c: (lambda v: round(st.median(v), 1) if v else "NA")([float(r[c]) for r in g if r[c] not in ("", "NA")])
        print(arm, start, len(g), "/".join(sorted({r["mode"] for r in g})), "/".join(sorted({r["md5"] for r in g})), *[med(c) for c in cols])
EOF
