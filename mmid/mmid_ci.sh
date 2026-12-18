#!/bin/bash
# AMD CI Linux gfx1151: test-backend-ops -o MUL_MAT_ID on each published release bundle listed in mmid/arms_ci.txt
# ("LABEL URL SHA256 TBO_TGZ"; the grafted test-backend-ops built from that release's exact source rides in mmid/).
set +e
H=$(cd "$(dirname "$0")" && pwd); WK=${AMD_CI_WORK:?}; O=$WK/out; mkdir -p $O
while read -r L U SHA TB <&3; do
  [ -z "$L" ] && continue; D=$WK/a_$L; rm -rf $D; mkdir -p $D; f=$WK/dl_$(basename $U)
  if [[ $U == parts:* ]]; then f=$WK/dl_${U#parts:}; cat $H/${U#parts:}.part* > $f; else [ -f $f ] || curl -sfL --retry 3 -o $f $U; fi
  got=$(sha256sum < $f | cut -c1-64); echo "$L $(basename $U) sha $got want $SHA"
  [ "$got" = "$SHA" ] || { echo "$L sha_mismatch" | tee -a $O/status.txt; continue; }
  tar xzf $f -C $D && tar xzf $H/$TB -C $D && chmod +x $D/test-backend-ops
  ls $D | grep -E '^libggml-(hip|vulkan|cuda)' > $O/${L}_backends.txt
  (cd $D && timeout 600 ./test-backend-ops support -o MUL_MAT_ID > $O/${L}_support.log 2>&1)
  KS=""; [[ $L == *_ks0 ]] && KS="GGML_CUDA_GRAPH_SRC_TYPE_CHECK=0"
  t0=$(date +%s); (cd $D && env $KS timeout 3600 ./test-backend-ops test -o MUL_MAT_ID > $O/${L}_mmid.log 2>&1); rc=$?
  echo "$L test rc=$rc $(( $(date +%s)-t0 )) s; $(grep -E 'tests passed|Backend .*:|OK$|FAIL$' $O/${L}_mmid.log | tail -4 | tr '\n' ' ')" | tee -a $O/status.txt
  rm -rf $D
done 3< $H/arms_ci.txt
echo "MMID CI DONE"
