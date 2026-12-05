#!/bin/bash
# linux_run.sh PLAN [REPS]: run a q4run plan with every bin and var prep found; rows to $AMD_CI_WORK/out/rows_<plan>.jsonl
set +e
W="$AMD_CI_WORK"; PLAN=$1; REPS=${2:-1}; n=$(basename "$PLAN" .json)
python3 -u "$GITHUB_WORKSPACE/q4amd/q4run.py" --plan "$GITHUB_WORKSPACE/q4amd/plans/$PLAN" --binargs-file "$W/binargs.txt" \
  --vars-file "$W/vars.txt" --out "$W/out/rows_$n.jsonl" --logdir "$W/out/logs_$n" --reps "$REPS" 2>&1 | tee "$W/out/run_$n.txt"
echo "plan $n done rc=${PIPESTATUS[0]}"
