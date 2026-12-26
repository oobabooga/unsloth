#!/bin/bash
# get.sh: fetches every ended V run that is not home yet; prints name, records, budget cuts, faults
cd "${WORKSPACE:?}"; renice -n 19 -p $$ >/dev/null
python amd_ci/push_queue.py status 2>/dev/null | grep 'w49-V-' | cut -c1-330
python amd_ci/push_queue.py status 2>/dev/null | grep -oE 'run=[0-9]+ linux amd-ci-w49-V-[a-z0-9.]+' | sed 's/run=//;s/ linux amd-ci-w49-V-/ /' | while read R N; do
  [ -n "$(find outputs/hcV/$N -name '*.json.gz' -print -quit 2>/dev/null)" ] && continue
  mkdir -p outputs/hcV/$N; gh run download $R --repo oobabooga/unsloth -D outputs/hcV/$N 2>&1 | tail -1; find outputs/hcV/$N -type d -name 'import_audit*' -exec rm -r {} + 2>/dev/null
  echo "HOME $N run $R: $(find outputs/hcV/$N -name '*.json.gz' | wc -l) records"
  grep -hoE '"(BUDGET|FATAL|ERR)?[^"]*(BUDGET|FATAL|ERR )[^"]{0,300}' $(find outputs/hcV/$N -name 'obs_*.json') | cut -c1-300 | head -12
done
