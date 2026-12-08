#!/bin/bash
# memwrap.sh REAL_BIN ARGS...: 1 s sampler of this process (it execs into the server), appended to $MEMDIR/mem_$MEMTAG.log:
# t memavail_kB hwm_kB rss_kB anon_kB file_kB majflt cpu_ticks gpu_busy_% vram_used_B
F=${MEMDIR:-.}/mem_${MEMTAG:-x}.log
C=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read d; do [ -e $d/mem_info_vram_used ] && echo $d && break; done)
echo "START $(date +%s.%N) $MEMTAG $*" >> $F
( P=$$
  while [ -d /proc/$P ]; do
    s=$(awk '/^VmRSS|^VmHWM|^RssAnon|^RssFile/{printf "%s ", $2}' /proc/$P/status 2>/dev/null)
    st=$(cut -d')' -f2 /proc/$P/stat 2>/dev/null | awk '{print $8, $12+$13}')
    echo "$(date +%s.%N) $(awk '/MemAvailable/{print $2}' /proc/meminfo) $s$st $(cat $C/gpu_busy_percent 2>/dev/null) $(cat $C/mem_info_vram_used 2>/dev/null)" >> $F
    sleep 1
  done ) &
exec "$@"
