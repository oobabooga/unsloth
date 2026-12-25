set -x; cd $WORKSPACE/scripts/ov24933; S="$DEGIMA_SSH"; W=$DEGIMA_WORKDIR
tar cz pod_side.sh pod_train.py probes | $S "mkdir -p $W && tar xz -C $W" || exit 1
$S "cd $W && bash pod_side.sh $W setup" < /dev/null || exit 1
$S "$DEGIMA_MODELS get unsloth/Qwen3-8B-bnb-4bit --need 8" < /dev/null
$S "cd $W && export DEGIMA_MODEL_CACHE=$DEGIMA_MODEL_CACHE && $DEGIMA_POD_LOCK run --owner $DEGIMA_LEASE --what 'ws197 pr24933' -- bash pod_side.sh $W run" < /dev/null
