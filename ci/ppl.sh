#!/bin/bash
# Accuracy: llama-perplexity -c 2048 --chunks 20 wikitext-2, lazy off, both arms, no ballast.
set +e
set -a; . $W/backend.env; set +a
for arm in OFF ON; do
  if [ $arm = OFF ]; then export LLAMA_FIT_UMA_INPUT=0; else unset LLAMA_FIT_UMA_INPUT; fi
  $W/src/build/bin/llama-perplexity -m "$MODEL" -f "$CORPUS" -c 2048 --chunks 20 -ngl 999 -fa on --lazy-mode off \
    > $LOGS/ppl-$arm.log 2>&1
  rc=$?; unset LLAMA_FIT_UMA_INPUT
  est=$(grep -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.]+' $LOGS/ppl-$arm.log)
  ppl=$(echo "$est" | awk '{print $5}'); err=$(echo "$est" | awk '{print $7}')
  echo "$arm rc=$rc $est" | tee -a $LOGS/ppl-summary.txt
  grep -E '^\[[0-9]+\]' $LOGS/ppl-$arm.log | tail -1 >> $LOGS/ppl-summary.txt
  echo "accuracy:ppl-c2048-chunks20,$arm,ppl,${ppl:-NA},ppl" >> $LOGS/rows.csv
  echo "accuracy:ppl-c2048-chunks20,$arm,ppl_err,${err:-NA},ppl" >> $LOGS/rows.csv
  echo "accuracy:ppl-c2048-chunks20,$arm,exit,$rc,code" >> $LOGS/rows.csv
done
