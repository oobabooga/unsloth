# until one more ticket of H ended or staging st6 ended, at most 54 min
cd $WORKSPACE; k() { python amd_ci/push_queue.py status 2>&1 | /usr/bin/grep -E "^ +[0-9]+ .*amd-ci-w49-H-" | sed 's/.*amd-ci-w49-//;s/ .*//' | sort | tr '\n' ' '; }
A=$(k); s=$(/usr/bin/grep -c "=== EXIT" logs/ws49_H-st6.log); for i in $(seq 1 26); do sleep 122; N=$(k); gone=0; for t in $A; do case " $N" in *" $t "*) ;; *) gone=1; echo "ended: $t";; esac; done; [ "$(/usr/bin/grep -c "=== EXIT" logs/ws49_H-st6.log)" != "$s" ] && { echo st6 ended; break; }; [ $gone = 1 ] && break; done; echo "open: $N"; date
