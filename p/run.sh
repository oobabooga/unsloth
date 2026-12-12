#!/bin/bash
# AMD CI gfx1151 (Strix Halo, RADV): Vulkan iGPU host-buffer placement A/B on the shipped prebuilt b13146-mix-b2e591c.
# Arms: prebuilt (as shipped), base (prebuilt + locally built libllama of the same tree), head (base + the placement fix).
set -u
W=$AMD_CI_WORK; R=$W/out; mkdir -p $R $W/models; cd $W
log() { echo "[$(date +%T)] $*" | tee -a $R/steps.log; }
REPO=$GITHUB_WORKSPACE
{ uname -a; nproc; free -g; CD0=$(dirname $(ls /sys/class/drm/card*/device/mem_info_gtt_total | head -1)); echo "gtt_total=$(cat $CD0/mem_info_gtt_total) vram_total=$(cat $CD0/mem_info_vram_total)"; cat /sys/module/ttm/parameters/pages_limit; ldconfig -p | grep libvulkan.so.1; ls /usr/share/vulkan/icd.d; } 2>&1 | tee $R/hostinfo.txt
VKLIB=""
if ! ldconfig -p | grep -q libvulkan.so.1; then
  curl -sSL -A curl/8.5.0 -o vksdk.tar.xz https://sdk.lunarg.com/sdk/download/1.4.321.1/linux/vulkansdk-linux-x86_64-1.4.321.1.tar.xz && mkdir -p vksdk && tar xJf vksdk.tar.xz -C vksdk --strip-components=1
  VKLIB=$(dirname $(find $W/vksdk -name 'libvulkan.so.1' | head -1)); log "vulkan loader from SDK: $VKLIB"
fi
dl() { curl -sS -L --retry 5 -o models/$(basename $2) "https://huggingface.co/$1/resolve/$3/$2"; echo "DONE $2 rc=$? $(date +%T) $(stat -c %s models/$(basename $2))" >> $R/dl.log; }
dl unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-UD-Q4_K_XL.gguf e87f176479d0855a907a41277aca2f8ee7a09523 &
dl unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf a483e9e6cbd595906af30beda3187c2663a1118c &
dl unsloth/GLM-4.5-Air-GGUF Q4_K_M/GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf 506d64aa8c5cfe9dbbf00bc7a15739438f83204d &
dl unsloth/GLM-4.5-Air-GGUF Q4_K_M/GLM-4.5-Air-Q4_K_M-00002-of-00002.gguf 506d64aa8c5cfe9dbbf00bc7a15739438f83204d &
mkdir -p prebuilt && curl -sSL https://github.com/unslothai/llama.cpp/releases/download/b13146-mix-b2e591c/app-b13146-mix-b2e591c-linux-x64-vulkan.tar.gz | tar xz -C prebuilt
tar xzf $REPO/p/ov.tar.gz -C $W
PB=$W/prebuilt; bash $REPO/p/mkarm.sh $PB $W/ov_base $W/bin_base; bash $REPO/p/mkarm.sh $PB $W/ov_head $W/bin_head
export LD_LIBRARY_PATH_EXTRA=$VKLIB
LD_LIBRARY_PATH=$W/bin_head${VKLIB:+:$VKLIB} $W/bin_head/llama-server --list-devices 2>&1 | tee -a $R/steps.log
LD_LIBRARY_PATH=$W/bin_head $W/bin_head/llama-server --help 2>&1 | grep -c cpu-host-buffer | sed 's/^/head has flag: /' | tee -a $R/steps.log
LD_LIBRARY_PATH=$W/bin_base $W/bin_base/llama-server --help 2>&1 | grep -c cpu-host-buffer | sed 's/^/base has flag: /' | tee -a $R/steps.log
wait; cat $R/dl.log
CD=$(dirname $(ls /sys/class/drm/card*/device/mem_info_vram_total | head -1)); GTT=$CD/mem_info_gtt_used
srv() { # name bindir model extra...
  local n=$1 b=$2 m=$3; shift 3; local L=$R/srv_$n.log
  log "srv $n: $b $m $*"
  ( peak=0; while :; do g=$(cat $GTT); [ $g -gt $peak ] && peak=$g && echo $peak > $R/gttpeak_$n; sleep 0.5; done ) & local sp=$!
  LD_LIBRARY_PATH=$b${VKLIB:+:$VKLIB} timeout 1500 $b/llama-server -m models/$m --host 127.0.0.1 --port 18090 -c 4096 -fa on -t 16 -lv 4 "$@" > $L 2>&1 & local pid=$!
  local ok=0
  for i in $(seq 1 1400); do
    if ! kill -0 $pid 2>/dev/null; then break; fi
    if curl -sf http://127.0.0.1:18090/health >/dev/null 2>&1; then ok=1; break; fi
    sleep 1
  done
  local ans=""
  if [ $ok = 1 ]; then
    ans=$(curl -s -m 300 http://127.0.0.1:18090/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"What is 2+2? Reply with just the number."}],"max_tokens":256,"temperature":0}' | jq -c '{c:.choices[0].message.content[0:80], t:.timings|{prompt_per_second,predicted_per_second}}' 2>&1)
    sleep 1
  fi
  local alive=0; kill -0 $pid 2>/dev/null && alive=1
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; local rc=$?
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  local pk=$(cat $R/gttpeak_$n 2>/dev/null || echo 0); grep -E "oom_kill" /sys/fs/cgroup/memory.events | sed "s/^/  [$n] cg /" | tee -a $R/summary.txt
  echo "RESULT $n healthy=$ok alive_after_req=$alive rc=$rc gtt_peak_gib=$(awk "BEGIN{printf \"%.2f\", $pk/1073741824}") ans=$ans" | tee -a $R/summary.txt
  grep -E 'oom|Killed|memory.events|model buffer size|make_cpu_buft_list|ErrorDeviceLost|device lost|Not enough memory|error loading|failed to|cpu_host_buffer|overridden to|load_mode =' $L | sort | uniq -c | sort -rn | head -14 | sed "s/^/  [$n] /" | tee -a $R/summary.txt
  sleep 5
}

S4=Qwen3.5-4B-UD-Q4_K_XL.gguf; Q5=Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf; GLM=GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf
log "gtt_total=$(cat $CD/mem_info_gtt_total) free: $(free -g | sed -n 2p)"
# 1. CPU-assigned weights larger than the GTT pool (GLM-4.5-Air Q4_K_M, 68 GiB; GTT ~ half of RAM)
srv glm_prebuilt_cmoe $PB        $GLM -ngl 999 -cmoe
srv glm_base_cmoe     $W/bin_base $GLM -ngl 999 -cmoe
srv glm_head_cmoe     $W/bin_head $GLM -ngl 999 -cmoe
srv glm_head_cmoe_on  $W/bin_head $GLM -ngl 999 -cmoe --cpu-host-buffer on
srv glm_base_fit      $W/bin_base $GLM --fit on
srv glm_head_fit      $W/bin_head $GLM --fit on
LLAMA_ARG_CPU_HOST_BUFFER=on srv glm_head_fit_envon $W/bin_head $GLM --fit on
# 2. spilled model that fits GTT: both arms load; placement and speed
srv q5_base_ncmoe20 $W/bin_base $Q5 -ngl 999 -ncmoe 20
srv q5_head_ncmoe20 $W/bin_head $Q5 -ngl 999 -ncmoe 20
srv s4_base_ot $W/bin_base $S4 -ngl 999 -ot 'blk\.[0-9]+\.attn_output\.weight=CPU'
srv s4_head_ot $W/bin_head $S4 -ngl 999 -ot 'blk\.[0-9]+\.attn_output\.weight=CPU'
# 3. speed A/B, alternating arms, 3 rounds (A/A spread = round-to-round spread of each arm)
for rep in 1 2 3; do for a in base head; do
  b=$W/bin_$a; L="LD_LIBRARY_PATH=$b${VKLIB:+:$VKLIB}"
  env LD_LIBRARY_PATH=$b${VKLIB:+:$VKLIB} $b/llama-bench -m models/$S4 -ngl 99 -fa 1 -p 512 -n 128 -r 3 -o jsonl 2>>$R/bench_err.log | sed "s/^/{\"arm\":\"$a\",\"case\":\"s4_resident\",\"rep\":$rep,\"r\":/;s/$/}/" >> $R/bench.jsonl
  env LD_LIBRARY_PATH=$b${VKLIB:+:$VKLIB} $b/llama-bench -m models/$Q5 -ngl 99 -fa 1 -p 512 -n 128 -r 2 -o jsonl 2>>$R/bench_err.log | sed "s/^/{\"arm\":\"$a\",\"case\":\"q5_resident\",\"rep\":$rep,\"r\":/;s/$/}/" >> $R/bench.jsonl
  env LD_LIBRARY_PATH=$b${VKLIB:+:$VKLIB} $b/llama-bench -m models/$Q5 -ngl 99 -ncmoe 20 -fa 1 -p 512 -n 128 -r 2 -o jsonl 2>>$R/bench_err.log | sed "s/^/{\"arm\":\"$a\",\"case\":\"q5_ncmoe20\",\"rep\":$rep,\"r\":/;s/$/}/" >> $R/bench.jsonl
done; done
log "bench rows $(wc -l < $R/bench.jsonl)"
log ALL_DONE
