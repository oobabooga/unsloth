cd $WORKSPACE; sleep 60
for i in $(seq 1 200); do python amd_ci/push_queue.py status 2>&1 | /usr/bin/grep "amd-ci-w49-H-e2 " | /usr/bin/grep -qE "running|pushed|waiting" || { bash temp/amd_H/sub2.sh d3; break; }; sleep 180; done
