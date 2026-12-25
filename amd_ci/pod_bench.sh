set -x; cd $WORKSPACE/scripts/ov24933; S="$DEGIMA_SSH"; W=$DEGIMA_WORKDIR
tar cz pod_side.sh pod_train.py probes | $S "mkdir -p $W && tar xz -C $W" || exit 1
$S "cd $W && bash pod_side.sh $W setup" < /dev/null || exit 1
$S "cd $W && export DEGIMA_MODEL_CACHE=$DEGIMA_MODEL_CACHE && $DEGIMA_POD_LOCK run --owner $DEGIMA_LEASE --what 'ws197 pr24933 bench' -- bash pod_side.sh $W bench" < /dev/null
