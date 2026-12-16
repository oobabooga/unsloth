#!/bin/bash
# KLD, MTP off: BASE writes the reference logits, HEAD is scored against them. One context per call.
# usage: kld.sh <ctx> <chunks> <corpus>
set +e
set -a; . $W/backend.env; set +a
C=$1; N=$2; F=$3
B=2048; [ $C -lt 2048 ] && B=$C
P="-m $MODEL -ngl 999 -dev $DEV -lm none -fa auto -c $C -b $B -ub 512 --chunks $N -f $F"
REF=$W/ref_$C.bin
T=""; [ -x /usr/bin/time ] && T="/usr/bin/time -v"
echo "== ctx $C chunks $N -b $B -ub 512, corpus $(basename $F)"
$T $W/base/build/bin/llama-perplexity $P --kl-divergence-base $REF > $LOGS/ppl-base-$C.log 2>&1
echo "base rc=$? $(grep -E 'Final estimate' $LOGS/ppl-base-$C.log)"
grep -E 'Maximum resident' $LOGS/ppl-base-$C.log
$T $W/head/build/bin/llama-perplexity $P --kl-divergence --kl-divergence-base $REF > $LOGS/kld-head-$C.log 2>&1
echo "head rc=$?"
sed -n '/====== Perplexity statistics/,$p' $LOGS/kld-head-$C.log | grep -vE '^\s*$' | head -45
rm -f $REF
