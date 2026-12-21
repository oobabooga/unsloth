#!/bin/bash
# usage: kld.sh <tag> <batch>   (needs W, LOGS, MODEL, CORPUS)
# Arm 1 (BASE) writes the reference logits; every other arm is scored against them in the same job.
set +e
set -a; . $W/backend.env; set +a
TAG=$1; B=$2
REF=$W/ref_$TAG.kld
P=(-m "$MODEL" -f "$CORPUS" -c 512 -b $B -ub $B --chunks 30 -ngl 99 -fa on)
CPU=(--cpu-moe)
OT=(-ot 'blk\.(0|1|2|3)\.ffn_.*_exps\.=ROCm0' --cpu-moe)
MC=(--moe-cache-mib 8000)

arm() {  # arm <name> <build> <env-or-"-"> args...
  local n=$1 b=$2 e=$3; shift 3
  local log=$LOGS/kld-$TAG-$n.log t0=$(date +%s)
  echo "== [$TAG] $n: $b ${e/-/} $*" | tee -a $LOGS/arms.txt
  if [ "$e" = - ]; then $W/$b/build/bin/llama-perplexity "${P[@]}" "$@" > $log 2>&1
  else env $e $W/$b/build/bin/llama-perplexity "${P[@]}" "$@" > $log 2>&1; fi
  echo "   rc=$? $(( $(date +%s) - t0 ))s" | tee -a $LOGS/arms.txt
  grep -E 'MoE cache lookups|look up and fill the cache|n_batch|n_ubatch' $log | head -6 | sed 's/^/   /' | tee -a $LOGS/arms.txt
}

arm 1-base            base   -                          "${CPU[@]}" --kl-divergence-base $REF
[ -s $REF ] || { echo "::error::[$TAG] base wrote no reference logits"; tail -30 $LOGS/kld-$TAG-1-base.log; exit 1; }
ls -la $REF
arm 2-head-cache      head   -                          "${CPU[@]}" "${MC[@]}" -lv 4 --kl-divergence-base $REF --kl-divergence
arm 3-head-cache-host head   LLAMA_MOE_CACHE_DEVICE=0   "${CPU[@]}" "${MC[@]}" -lv 4 --kl-divergence-base $REF --kl-divergence
arm 4-mirror-cache    mirror -                          "${CPU[@]}" "${MC[@]}" -lv 4 --kl-divergence-base $REF --kl-divergence
arm 5-mirror-nocache  mirror -                          "${CPU[@]}"                    --kl-divergence-base $REF --kl-divergence
arm 6-base-4gpu       base   -                          "${OT[@]}"                     --kl-divergence-base $REF --kl-divergence
rm -f $REF
