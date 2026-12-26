#!/bin/bash
# wait.sh NAME...: ends when one of these tickets is no longer open, or after 54 minutes
cd "${WORKSPACE:?}"; renice -n 19 -p $$ >/dev/null; E=$((SECONDS + 3240))
while [ $SECONDS -lt $E ]; do
  S=$(python amd_ci/push_queue.py status 2>/dev/null); O=${S%%ended in the last*}
  if [ -n "$S" ]; then for n in "$@"; do grep -q "amd-ci-w49-V-$n " <<<"$O" || { echo "ENDED V-$n"; grep "V-$n " <<<"$S" | cut -c1-400; D=1; }; done; fi
  [ -n "$D" ] && exit 0; sleep 180
done; echo "still running"
