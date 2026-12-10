#!/usr/bin/env bash
# DC-091 probe 2: the MoE cache's host copy of memory-mapped experts on ROCm, Studio-like flags.
set -uo pipefail
W="$RUNNER_TEMP/w"; mkdir -p "$W"/{hf,tmp,logs}
export HF_HOME="$W/hf" TMPDIR="$W/tmp"
TAG=b13121-mix-284758d
echo "== host"; uname -a; nproc; free -m; id; swapon --show || true
echo "== cgroup"; cat /proc/self/cgroup; stat -fc %T /sys/fs/cgroup
LIMIT=""
if systemd-run --user --scope -q -p MemoryMax=1G -p MemorySwapMax=0 true 2>/dev/null; then LIMIT="systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0"
elif sudo -n systemd-run --scope -q -p MemoryMax=1G -p MemorySwapMax=0 true 2>/dev/null; then LIMIT="sudo -n --preserve-env systemd-run --scope -q -p MemoryMax=32G -p MemorySwapMax=0"
fi
echo "memory limiter: ${LIMIT:-none}"
curl -sSL -o "$W/l.tgz" "https://github.com/unslothai/llama.cpp/releases/download/$TAG/app-$TAG-linux-x64-rocm-gfx1151.tar.gz"
mkdir -p "$W/llama" && tar xzf "$W/l.tgz" -C "$W/llama"
SRV=$(find "$W/llama" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH="$(dirname "$SRV"):${LD_LIBRARY_PATH:-}"
python3 -m venv "$W/venv"; . "$W/venv/bin/activate"; pip install -q -U huggingface_hub
for q in UD-Q4_K_XL UD-IQ3_S; do hf download unsloth/Qwen4-35B-A3B-GGUF --include "$q/*" --local-dir "$W/m" >/dev/null 2>&1; done
ls -la "$W"/m/*/
FREE=$("$SRV" --list-devices 2>&1 | grep -oE '[0-9]+ MiB free' | head -1 | grep -oE '[0-9]+')
TARGET=$(( FREE - 16226 + 992 )); echo "device free $FREE MiB, emulating 16226 MiB free, --fit-target $TARGET"
PROMPT=$(python3 -c 'print(" ".join(["The quick brown fox jumps over the lazy dog."]*60))')
run() {  # name quant limit(0/1) env... -- args...
  local name=$1 quant=$2 lim=$3; shift 3; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local M; M=$(ls "$W"/m/$quant/*00001-of-00002.gguf)
  local log="$W/logs/$name.log" pre=()
  [ "$lim" = 1 ] && { [ -n "$LIMIT" ] || { echo "SKIP $name: no limiter"; return; }; read -ra pre <<< "$LIMIT"; }
  echo; echo "########## $name ($quant, limit32G=$lim): env=[${envs[*]}] args=[$*]"
  local before; before=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  "${pre[@]}" env "${envs[@]}" "$SRV" -m "$M" --port 8181 -c 262144 --parallel 1 --flash-attn on --fit on --fit-target "$TARGET" \
      --fit-ctx 262144 -ctk q8_0 -ctv q8_0 --cache-ram 4096 --no-warmup "$@" > "$log" 2>&1 &
  local launcher=$! pid="" peak_anon=0 ok=0
  for i in $(seq 1 1600); do
    [ -z "$pid" ] && pid=$(pgrep -n -f "llama-server -m $M" || true)
    if ! kill -0 $launcher 2>/dev/null; then wait $launcher; echo "DIED rc=$?"; break; fi
    if [ -n "$pid" ]; then a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status 2>/dev/null || echo 0); [ "${a:-0}" -gt $peak_anon ] && peak_anon=$a; fi
    if curl -sf localhost:8181/health >/dev/null 2>&1; then ok=1; break; fi; sleep 0.5
  done
  if [ $ok = 1 ]; then
    for k in 1 2 3; do
      curl -s -m 900 localhost:8181/completion -d "{\"prompt\": \"$PROMPT\", \"n_predict\": 128, \"temperature\": 0}" \
        | python3 -c 'import sys,json; t=json.load(sys.stdin)["timings"]; print("pp %.1f tok/s (%d tok), tg %.1f tok/s" % (t["prompt_per_second"], t["prompt_n"], t["predicted_per_second"]))' || echo "REQUEST FAILED"
    done
    if kill -0 $pid 2>/dev/null; then
      a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status); [ "$a" -gt $peak_anon ] && peak_anon=$a
      echo "RESULT $name: $(grep -E 'VmRSS|RssAnon|RssFile' /proc/$pid/status | tr -s ' \t' ' ' | tr '\n' ';') peak_anon=${peak_anon}MiB MemAvailable ${before}->$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
    else echo "RESULT $name: server died after load"; fi
  fi
  grep -E "materialize_mapped|host_map|init_device_lookup|MoE cache size|moe cache auto|CPU_Mapped model buffer|ROCm0 model buffer|failed|error|Killed|out of memory" "$log" | head -20
  [ -n "$pid" ] && kill $pid 2>/dev/null; kill $launcher 2>/dev/null; wait $launcher 2>/dev/null; sleep 3
  dmesg 2>/dev/null | grep -iE "oom|killed process" | tail -3 || true
}
run q4_mat     UD-Q4_K_XL 0 -- --lazy-mode off --moe-cache-mib auto
run q4_nomat   UD-Q4_K_XL 0 LLAMA_MOE_CACHE_MATERIALIZE=0 -- --lazy-mode off --moe-cache-mib auto
run iq3_mat    UD-IQ3_S 0 -- --lazy-mode off --moe-cache-mib auto
run iq3_nomat  UD-IQ3_S 0 LLAMA_MOE_CACHE_MATERIALIZE=0 -- --lazy-mode off --moe-cache-mib auto
run iq3_mat_32g    UD-IQ3_S 1 -- --lazy-mode off --moe-cache-mib auto
run iq3_nomat_32g  UD-IQ3_S 1 LLAMA_MOE_CACHE_MATERIALIZE=0 -- --lazy-mode off --moe-cache-mib auto
run iq3_nocache_32g UD-IQ3_S 1 -- --lazy-mode off
echo done
