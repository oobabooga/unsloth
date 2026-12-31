#!/bin/bash
log() { echo "[$(date -u +%T)] $*"; }
O=$F8/out; mkdir -p $F8/bins; cd $F8
. $F8/kit/VERS   # the one place for the versions
get() { # NAME URL SHA|-
  [ -e $F8/bins/$1/OK ] && return 0; local t=$F8/dl_$1 h d; rm -rf "${F8:?}/dl_$1"; mkdir -p $t
  curl -sSfL --retry 4 -o $t/a.tgz "$2" || { log "download failed $2"; return 1; }; h=$(sha256sum $t/a.tgz | cut -d' ' -f1); echo "$h $2" >> $O/bin_sha.txt
  [ "$3" = - ] || [ $h = "$3" ] || { log "SHA WRONG $1 $h"; return 1; }
  tar xzf $t/a.tgz -C $t && rm $t/a.tgz; d=$(dirname "$(find $t -name llama-server -type f | head -1)"); rm -rf "${F8:?}/bins/$1"; mv "$d" $F8/bins/$1; rm -rf "${F8:?}/dl_$1"; touch $F8/bins/$1/OK; }
if [ $KIND = amd ]; then
  get u https://github.com/unslothai/llama.cpp/releases/download/$UT/app-$UT-linux-x64-rocm-$FAM.tar.gz $([ $FAM = gfx120X ] && echo 789043ffcef410dc34bb9db6d146639effa908bbe7ace60b20e7651dd2c0a184 || echo -)
  get uvk https://github.com/unslothai/llama.cpp/releases/download/$UT/app-$UT-linux-x64-vulkan.tar.gz 3b09c16ab33a6b521cd5f038717dd55e2a7f199a725202ea191500221bcd1e40; echo $UT > $F8/bins/uvk/PKG_TAG
fi
