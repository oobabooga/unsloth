#!/bin/bash
# usage: fitplan.sh   Fit plan: condition {none, ballast} x arm {OFF, ON} x lazy {on, off}.
# Writes $W/plan/<cond>-<arm>-lazy<l>.txt (stdout "-c N -ngl M") and results rows.
set +e
. $W/ci/mem.sh; set -a; . $W/backend.env; set +a
mkdir -p $W/plan
B=$(ballast_size); echo "ballast for this host: ${B} GiB ($(mem_snapshot))" | tee $LOGS/ballast-size.txt
echo "$B" > $W/ballast_gib
for cond in none ballast; do
  [ $cond = ballast ] && { ballast_start $B || exit 1; }
  echo "[$cond] $(mem_snapshot)" | tee -a $LOGS/plan-mem.txt
  for arm in OFF ON; do
    for lazy in on off; do
      tag=$cond-$arm-lazy$lazy
      if [ $arm = OFF ]; then export LLAMA_FIT_UMA_INPUT=0; else unset LLAMA_FIT_UMA_INPUT; fi
      $W/src/build/bin/llama-fit-params -m "$MODEL" -ngl 999 -fa on --parallel 4 --fit-target 0 --lazy-mode $lazy -v \
        > $W/plan/$tag.txt 2> $LOGS/fit-$tag.log
      rc=$?
      unset LLAMA_FIT_UMA_INPUT
      c=$(grep -oE -- '-c [0-9]+' $W/plan/$tag.txt | awk '{print $2}')
      ngl=$(grep -oE -- '-ngl -?[0-9]+' $W/plan/$tag.txt | awk '{print $2}')
      line=$(grep -m1 'unified memory: ' $LOGS/fit-$tag.log)
      echo "$tag rc=$rc -c ${c:-?} -ngl ${ngl:-?} | ${line:-no cap line}" | tee -a $LOGS/plan-summary.txt
      echo "fit_plan:lazy-$lazy:$cond,$arm,n_ctx,${c:-NA},tokens" >> $LOGS/rows.csv
      echo "fit_plan:lazy-$lazy:$cond,$arm,ngl,${ngl:-NA},layers" >> $LOGS/rows.csv
      echo "fit_plan:lazy-$lazy:$cond,$arm,exit,$rc,code" >> $LOGS/rows.csv
    done
  done
  [ $cond = ballast ] && ballast_stop
done
echo "condition ballast = ${B} GiB of touched host memory held by another process" >> $LOGS/plan-summary.txt
