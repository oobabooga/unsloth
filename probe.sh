#!/usr/bin/env bash
# DC-091 A/B: Studio's reporter plan (main) vs the fix (LLAMA_MOE_CACHE_MATERIALIZE=0) on ROCm.
# The expert placement of the 6900 XT log is forced (-ot exps=CPU, --moe-cache-mib 6858): these
# APUs' fitter otherwise declines the cache, which a 16 GB discrete card takes.
set -uo pipefail
W="$RUNNER_TEMP/w"; mkdir -p "$W"/{hf,tmp,logs}
export HF_HOME="$W/hf" TMPDIR="$W/tmp"
TAG=b13121-mix-284758d
echo "== host"; uname -a; free -m; swapon --show || true
LIMIT=(systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0)
"${LIMIT[@]}" true && echo "limiter ok: ${LIMIT[*]}" || { echo "no limiter"; LIMIT=(); }
curl -sSL -o "$W/l.tgz" "https://github.com/unslothai/llama.cpp/releases/download/$TAG/app-$TAG-linux-x64-rocm-gfx1151.tar.gz"
mkdir -p "$W/llama" && tar xzf "$W/l.tgz" -C "$W/llama"
SRV=$(find "$W/llama" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH="$(dirname "$SRV"):${LD_LIBRARY_PATH:-}"
python3 -m venv "$W/venv"; . "$W/venv/bin/activate"; pip install -q -U huggingface_hub
for q in UD-IQ3_S UD-Q4_K_XL; do hf download unsloth/Qwen4-35B-A3B-GGUF --include "$q/*" --local-dir "$W/m" >/dev/null 2>&1; done
ls -la "$W"/m/*/
SHORT=$(python3 -c 'print(" ".join(["The quick brown fox jumps over the lazy dog."]*60))')
LONG=$(python3 -c 'import random; random.seed(0); w="alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split(); print(" ".join(random.choice(w) for _ in range(6000)))')
run() {  # name quant limit(0/1) env... -- extra args
  local name=$1 quant=$2 lim=$3; shift 3; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local M; M=$(ls "$W"/m/$quant/*00001-of-00002.gguf)
  local log="$W/logs/$name.log" pre=()
  [ "$lim" = 1 ] && pre=("${LIMIT[@]}")
  echo; echo "########## $name ($quant, cgroup32G=$lim) env=[${envs[*]}]"
  # Studio's emitted reporter argv (main == fix), with the 6900 XT's expert placement forced.
  "${pre[@]}" env "${envs[@]}" "$SRV" -m "$M" --port 8181 --parallel 1 --flash-attn on --no-context-shift \
      -c 262144 --ubatch-size 2048 --cache-ram 8192 --jinja --fit off -ngl 99 -ot "exps=CPU" \
      --moe-cache-mib 6858 --no-warmup "$@" > "$log" 2>&1 &
  local launcher=$! pid="" peak_anon=0 ok=0
  for i in $(seq 1 1600); do
    [ -z "$pid" ] && pid=$(pgrep -n -f "llama-server -m $M" || true)
    if ! kill -0 $launcher 2>/dev/null; then wait $launcher; echo "DIED during load rc=$?"; break; fi
    if [ -n "$pid" ]; then a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status 2>/dev/null || echo 0); [ "${a:-0}" -gt $peak_anon ] && peak_anon=$a; fi
    if curl -sf localhost:8181/health >/dev/null 2>&1; then ok=1; break; fi; sleep 0.5
  done
  if [ $ok = 1 ]; then
    echo "LOADED $name: $(grep -E 'RssAnon|RssFile' /proc/$pid/status | tr -s ' \t' ' ' | tr '\n' ';') peak_anon=${peak_anon}MiB"
    for p in SHORT LONG SHORT; do
      curl -s -m 1200 localhost:8181/completion -d "{\"prompt\": \"${!p}\", \"n_predict\": 128, \"temperature\": 0}" \
        | python3 -c 'import sys,json; t=json.load(sys.stdin)["timings"]; print("pp %.1f tok/s (%d tok), tg %.1f tok/s" % (t["prompt_per_second"], t["prompt_n"], t["predicted_per_second"]))' 2>/dev/null || echo "REQUEST FAILED ($p)"
      if [ -n "$pid" ] && kill -0 $pid 2>/dev/null; then a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status); [ "$a" -gt $peak_anon ] && peak_anon=$a; fi
    done
    if kill -0 $pid 2>/dev/null; then
      echo "RESULT $name: alive; $(grep -E 'RssAnon|RssFile' /proc/$pid/status | tr -s ' \t' ' ' | tr '\n' ';') peak_anon=${peak_anon}MiB"
    else wait $launcher; echo "RESULT $name: SERVER DIED after load rc=$? peak_anon=${peak_anon}MiB"; fi
  fi
  grep -E "materialize_mapped|host_map|init_device_lookup|MoE cache size|CPU_Mapped model buffer|ROCm0 model buffer|lazy read|failed|error|Killed|out of memory|bad_alloc" "$log" | head -14
  [ -n "$pid" ] && kill $pid 2>/dev/null; kill $launcher 2>/dev/null; wait $launcher 2>/dev/null; sleep 5
}
run q4_main  UD-Q4_K_XL 0 --
run q4_fix   UD-Q4_K_XL 0 LLAMA_MOE_CACHE_MATERIALIZE=0 --
run iq3_main_32g UD-IQ3_S 1 --
run iq3_fix_32g  UD-IQ3_S 1 LLAMA_MOE_CACHE_MATERIALIZE=0 --
run q4_main_32g  UD-Q4_K_XL 1 --
run q4_fix_32g   UD-Q4_K_XL 1 LLAMA_MOE_CACHE_MATERIALIZE=0 --
echo done
