#!/bin/bash
# helpers sourced by the steps: gtt_dev, mem_snapshot, ballast_size, ballast_start, ballast_stop
gtt_dev() { for d in /sys/class/drm/card[0-9]*; do case "$(basename $d)" in *-*) continue;; esac
  [ -r $d/device/mem_info_gtt_total ] && { echo $d/device; return; }; done; }
mem_snapshot() {  # one line: MemAvailable, SwapFree, GTT used/total in MiB
  local dv=$(gtt_dev)
  echo "MemAvailable=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo)/1024 ))MiB SwapFree=$(( $(awk '/SwapFree/{print $2}' /proc/meminfo)/1024 ))MiB" \
       "GTT_used=$(( $(cat $dv/mem_info_gtt_used)>>20 ))MiB GTT_total=$(( $(cat $dv/mem_info_gtt_total)>>20 ))MiB VRAM_total=$(( $(cat $dv/mem_info_vram_total)>>20 ))MiB"
}
# Ballast so that MemAvailable ends about 4 GiB under the GPU's free GTT: then the ON cap
# (MemAvailable - 11 GiB input layer) sits well under what the GPU reports, as on a host where
# other processes hold memory. BALLAST_GIB overrides.
ballast_size() {
  [ -n "$BALLAST_GIB" ] && { echo $BALLAST_GIB; return; }
  local dv=$(gtt_dev) avail free
  avail=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo)/1024/1024 ))
  free=$(( ($(cat $dv/mem_info_gtt_total) - $(cat $dv/mem_info_gtt_used)) >> 30 ))
  local b=$(( avail - (free - 4) )); [ $b -lt 0 ] && b=0; echo $b
}
ballast_start() {  # $1 GiB
  rm -f $W/ballast.ready
  [ "$1" = 0 ] && return
  nohup python3 -I $W/ci/ballast.py $1 $W/ballast.ready > $LOGS/ballast.log 2>&1 &
  echo $! > $W/ballast.pid
  while [ ! -f $W/ballast.ready ]; do kill -0 $(cat $W/ballast.pid) || { echo "::error::ballast died"; return 1; }; sleep 2; done
  echo "ballast ${1} GiB up: $(mem_snapshot)"
}
ballast_stop() { [ -f $W/ballast.pid ] && kill $(cat $W/ballast.pid) 2>/dev/null; rm -f $W/ballast.pid; sleep 3; }
