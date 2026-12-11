#!/usr/bin/env bash
# DC-091 A/B with the 6900 XT's registration failure emulated (LD_PRELOAD shim): main vs fix.
set -uo pipefail
W="$RUNNER_TEMP/w"; mkdir -p "$W"/{hf,tmp,logs}
export HF_HOME="$W/hf" TMPDIR="$W/tmp"
TAG=b13121-mix-284758d
echo "== host"; uname -a; free -m
LIMIT=(systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0)
"${LIMIT[@]}" true && echo "limiter ok" || { echo "no limiter"; LIMIT=(); }
curl -sSfL -o "$W/shim.c" "https://raw.githubusercontent.com/oobabooga/unsloth/${GITHUB_SHA}/shim.c"
gcc -O2 -shared -fPIC -o "$W/shim.so" "$W/shim.c" -ldl && echo "shim built"
curl -sSL -o "$W/l.tgz" "https://github.com/unslothai/llama.cpp/releases/download/$TAG/app-$TAG-linux-x64-rocm-gfx1151.tar.gz"
mkdir -p "$W/llama" && tar xzf "$W/l.tgz" -C "$W/llama"
SRV=$(find "$W/llama" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH="$(dirname "$SRV"):${LD_LIBRARY_PATH:-}"
python3 -m venv "$W/venv"; . "$W/venv/bin/activate"; pip install -q -U huggingface_hub
for q in UD-Q4_K_XL; do hf download unsloth/Qwen4-35B-A3B-GGUF --include "$q/*" --local-dir "$W/m" >/dev/null 2>&1; done
SHORT=$(python3 -c 'print(" ".join(["The quick brown fox jumps over the lazy dog."]*60))')
LONG=$(python3 -c 'import random; random.seed(0); w="alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split(); print(" ".join(random.choice(w) for _ in range(6000)))')
run() {  # name quant limit(0/1) env... -- args...
  local name=$1 quant=$2 lim=$3; shift 3; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local M; M=$(ls "$W"/m/$quant/*00001-of-00002.gguf)
  local log="$W/logs/$name.log" pre=() shimenv=("LD_PRELOAD=$W/shim.so")
  [ -n "${NOSHIM:-}" ] && shimenv=("-u" "LD_PRELOAD")
  [ "$lim" = 1 ] && pre=("${LIMIT[@]}")
  echo; echo "########## $name ($quant, cgroup32G=$lim) env=[${envs[*]}]"
  # Studio's planned reporter argv (main == fix), the 6900 XT's expert placement forced.
  "${pre[@]}" env "${shimenv[@]}" "${envs[@]}" "$SRV" -m "$M" --port 8181 --parallel 1 \
      --flash-attn on --no-context-shift -c 262144 --ubatch-size 2048 --cache-ram 8192 --jinja \
      --fit off -ngl 99 -ot "exps=CPU" --moe-cache-mib 6858 --no-warmup "$@" > "$log" 2>&1 &
  local launcher=$! pid="" peak=0 ok=0
  for i in $(seq 1 1600); do
    [ -z "$pid" ] && pid=$(pgrep -n -f "llama-server -m $M" || true)
    if ! kill -0 $launcher 2>/dev/null; then wait $launcher; echo "DIED during load rc=$?"; break; fi
    if [ -n "$pid" ]; then a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status 2>/dev/null || echo 0); [ "${a:-0}" -gt $peak ] && peak=$a; fi
    if curl -sf localhost:8181/health >/dev/null 2>&1; then ok=1; break; fi; sleep 0.5
  done
  if [ $ok = 1 ]; then
    echo "LOADED $name: $(grep -E 'RssAnon|RssFile' /proc/$pid/status | tr -s ' \t' ' ' | tr '\n' ';') peak_anon=${peak}MiB"
    for p in SHORT LONG SHORT SHORT; do
      curl -s -m 1200 localhost:8181/completion -d "{\"prompt\": \"${!p}\", \"n_predict\": 128, \"temperature\": 0}" \
        | python3 -c 'import sys,json; t=json.load(sys.stdin)["timings"]; print("pp %.1f tok/s (%d tok), tg %.1f tok/s" % (t["prompt_per_second"], t["prompt_n"], t["predicted_per_second"]))' 2>/dev/null || echo "REQUEST FAILED ($p)"
      if kill -0 $pid 2>/dev/null; then a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status); [ "$a" -gt $peak ] && peak=$a; fi
    done
    if kill -0 $pid 2>/dev/null; then echo "RESULT $name: alive $(grep -E 'RssAnon|RssFile' /proc/$pid/status | tr -s ' \t' ' ' | tr '\n' ';') peak_anon=${peak}MiB"
    else wait $launcher; echo "RESULT $name: SERVER DIED rc=$? peak_anon=${peak}MiB"; fi
  fi
  grep -E "dc091-shim|common_moe_cache_load_mode|host_map|materialize_mapped|init_device_lookup|cannot map the host experts|MoE cache size|common_moe_cache_load_mode|load_tensors: .*buffer size|Killed|out of memory|bad_alloc" "$log" | sed -E "s/^[0-9.]+ //" | sort | uniq -c | sort -rn | head -16
  [ -n "$ok" ] && [ "$ok" = 0 ] && { echo "--- log tail"; tail -n 8 "$log" | cut -c1-220; }
  [ -n "$pid" ] && kill $pid 2>/dev/null; kill $launcher 2>/dev/null; wait $launcher 2>/dev/null; sleep 5
}
run q4_main     UD-Q4_K_XL 0 -- --load-mode mmap
run q4_fix      UD-Q4_K_XL 0 LLAMA_MOE_CACHE_MATERIALIZE=0 -- --load-mode mmap
run q4_main2    UD-Q4_K_XL 0 -- --load-mode mmap
run q4_fix2     UD-Q4_K_XL 0 LLAMA_MOE_CACHE_MATERIALIZE=0 -- --load-mode mmap
NOSHIM=1 run q4_noshim UD-Q4_K_XL 0 -- --load-mode mmap
echo done
