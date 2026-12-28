#!/bin/bash
# wsl.sh PROBE.py : inside WSL2 (Ubuntu-24.04), published package only
set -u; B=$HOME/ws33_smallk; mkdir -p $B; cd $B || exit 1; exec > >(tee run.log) 2>&1; export HSA_ENABLE_DXG_DETECTION=1
A=app-b13683-mix-c46bd51-linux-x64-rocm-gfx1151.tar.gz; curl -sSfL --retry 5 -o $A https://github.com/unslothai/llama.cpp/releases/download/b13683-mix-c46bd51/$A
[ "$(sha256sum $A | cut -d' ' -f1)" = 7dee1ab466c406029d9b6150062aeb029f8c010a0a8010f81e8704b889398cee ] || { echo "STOP package"; exit 1; }
mkdir -p p && tar xzf $A -C p && rm $A; D=$B/$(dirname "$(find p -name 'libggml-base.so*' | head -1)"); python3 -c 'import numpy' 2>/dev/null && PY=python3 || { python3 -m venv v && v/bin/pip -q install numpy && PY=v/bin/python; } || { echo "STOP numpy"; exit 1; }
cat /opt/rocm/.info/version; uname -r
for i in 1 2; do LD_LIBRARY_PATH=/opt/rocm/lib:$D $PY -u "$1" "$D" 3 2>&1 | tee smallk_$i.txt; done
echo "ALL DONE"
