#!/usr/bin/env bash
# run_norm.sh BENCH LOG: every step of the channel norm on its own, one process per cell; the largest shapes last
set -u; B=${1:?}; O=${2:?}; : > "$O"
cell() { timeout 150 "$B" "$@" > ncell.txt 2>&1; local rc=$?; grep -E '^(device|CELL)' ncell.txt >> "$O"; grep -q '^CELL' ncell.txt || echo "CELL $* LOST rc $rc $(tail -n 3 ncell.txt | tr '\n' ' ' | cut -c1-300)" >> "$O"; }
for s in tiny wan-480 ltx-512-mid ltx-256-mid ltx-128-mid wan-1024 wan-512 wan-256 ltx-512 ltx-256 ltx-128; do for d in first rms back2d back new old; do cell $s $d; done; done
for s in ltx-128-mid ltx-256-mid wan-480; do for d in old new back back2d; do cell $s $d; done; done
