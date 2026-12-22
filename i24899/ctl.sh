#!/bin/bash
# failing control and fix on the final commits (b13559 and upstream master), software Vulkan (lavapipe, limit 65535)
H=$(cd "$(dirname "$0")" && pwd); O=$AMD_CI_WORK/out; : > $O/result.txt
for j in D2:pin2 C2:up2; do n=${j%:*}; d=$AMD_CI_WORK/$n; mkdir -p $d; cp $H/job$n.sh $H/${j#*:}.patch $d/; (cd $d && bash job$n.sh); mkdir -p $O/$n; cp -r $d/out/. $O/$n/; { echo "== $n"; cat $d/out/result.txt; } >> $O/result.txt; done
[ $(grep -c '^\[.*DONE' $O/result.txt) = 2 ] && echo DONE >> $O/result.txt
