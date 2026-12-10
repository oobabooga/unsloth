#!/usr/bin/env bash
# DC-091 probe: host RAM of llama-server's MoE cache on a memory-mapped ROCm load.
set -uo pipefail
W="$RUNNER_TEMP/w"; mkdir -p "$W"/{hf,tmp,logs}
export HF_HOME="$W/hf" TMPDIR="$W/tmp"
TAG=b13121-mix-284758d
echo "== host"; uname -a; nproc; free -m; ulimit -l; grep -E 'MemTotal|MemAvailable' /proc/meminfo; id
curl -sSL -o "$W/l.tgz" "https://github.com/unslothai/llama.cpp/releases/download/$TAG/app-$TAG-linux-x64-rocm-gfx1151.tar.gz"
mkdir -p "$W/llama" && tar xzf "$W/l.tgz" -C "$W/llama"
SRV=$(find "$W/llama" -name llama-server -type f | head -1); echo "server: $SRV"
export LD_LIBRARY_PATH="$(dirname "$SRV"):${LD_LIBRARY_PATH:-}"
"$SRV" --list-devices 2>&1 | tail -5
python3 -m venv "$W/venv"; . "$W/venv/bin/activate"; pip install -q -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ3_S/*" --local-dir "$W/m" >/dev/null 2>&1 || hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ3_S/*" --local-dir "$W/m"
M=$(ls "$W"/m/UD-IQ3_S/*00001-of-00002.gguf); ls -la "$W"/m/UD-IQ3_S/
FREE=$("$SRV" --list-devices 2>&1 | grep -oE '[0-9]+ MiB free' | head -1 | grep -oE '[0-9]+')
EMU=${EMU_MIB:-16226}; TARGET=$(( FREE - EMU + 992 )); echo "device free $FREE MiB, emulating $EMU MiB free, --fit-target $TARGET"
PROMPT=$(python3 -c 'print(" ".join(["The quick brown fox jumps over the lazy dog."]*60))')
run() {  # name, env..., -- args...
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local log="$W/logs/$name.log"
  echo; echo "########## $name: env=[${envs[*]}] args=[$*]"
  local before=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  env "${envs[@]}" "$SRV" -m "$M" --port 8181 -c 32768 --parallel 1 --flash-attn on --fit on --fit-target "$TARGET" \
      -ctk q8_0 -ctv q8_0 --no-warmup "$@" > "$log" 2>&1 &
  local pid=$! peak_anon=0 peak_lck=0 ok=0
  for i in $(seq 1 1200); do
    if ! kill -0 $pid 2>/dev/null; then echo "DIED rc=$(wait $pid; echo $?)"; break; fi
    a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status 2>/dev/null || echo 0); [ "${a:-0}" -gt $peak_anon ] && peak_anon=$a
    l=$(awk '/VmLck/{print int($2/1024)}' /proc/$pid/status 2>/dev/null || echo 0); [ "${l:-0}" -gt $peak_lck ] && peak_lck=$l
    if curl -sf localhost:8181/health >/dev/null 2>&1; then ok=1; break; fi; sleep 0.5
  done
  if [ $ok = 1 ]; then
    for k in 1 2; do
      curl -s localhost:8181/completion -d "{\"prompt\": \"$PROMPT\", \"n_predict\": 128, \"temperature\": 0}" \
        | python3 -c 'import sys,json; t=json.load(sys.stdin)["timings"]; print("pp %.1f tok/s (%d tok), tg %.1f tok/s" % (t["prompt_per_second"], t["prompt_n"], t["predicted_per_second"]))'
    done
    a=$(awk '/RssAnon/{print int($2/1024)}' /proc/$pid/status); [ "$a" -gt $peak_anon ] && peak_anon=$a
    echo "RESULT $name: $(grep -E 'VmRSS|RssAnon|RssFile|VmLck' /proc/$pid/status | tr -s ' \t' ' ' | tr '\n' ';') peak_anon=${peak_anon}MiB peak_lck=${peak_lck}MiB MemAvailable ${before}->$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
  fi
  grep -E "materialize_mapped|host_map|init_device_lookup|MoE cache size|moe cache auto|CPU_Mapped model buffer|ROCm0 model buffer|lazy read|mlock|failed|error" "$log" | head -20
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 3
}
run cache_mmap -- --lazy-mode off --moe-cache-mib auto
run cache_mmap_nomat LLAMA_MOE_CACHE_MATERIALIZE=0 -- --lazy-mode off --moe-cache-mib auto
run nocache_mmap -- --lazy-mode off
run cache_mmap_lazytable -- --moe-cache-mib auto
run cache_mlock -- --lazy-mode off --load-mode mmap+mlock --moe-cache-mib auto
run cache_none -- --lazy-mode off --load-mode none --moe-cache-mib auto
echo done
