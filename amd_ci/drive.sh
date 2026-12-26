cd $WORKSPACE
st() { python amd_ci/push_queue.py status 2>&1 | /usr/bin/grep -E "amd-ci-w49-H-$1 " | /usr/bin/grep -cE "running|pushed|waiting"; }
a=0; b=0
for i in $(seq 1 200); do
  [ $a = 0 ] && [ "$(st b)" = 0 ] && { bash temp/amd_H/sub2.sh d2; a=1; }
  [ $b = 0 ] && [ "$(st e)" = 0 ] && { bash temp/amd_H/sub2.sh d3; b=1; }
  [ $a$b = 11 ] && break; sleep 180
done
