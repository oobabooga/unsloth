#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# q51_job.sh TQ_BIN SERVER_DIR MODEL DRAFT TEXT OUT THREADS ROUNDS CELLS N_PREDICT: q5_1 microbench, pick the best packed and the best raw form, server A/B
set -u
T=$1; B=$2; M=$3; D=$4; X=$5; O=$6; TH=$7; R=$8; C=$9; NP=${10}; K=$(cd "$(dirname "$0")" && pwd); mkdir -p "$O"
"$T" 2>&1 | tail -1 | tee "$O/unit.txt"; GGML_CPU_REPACK_Q51_COLS=1 "$T" 2>&1 | tail -1 | tee -a "$O/unit.txt"
[ "$(grep -c 'cases OK' "$O/unit.txt")" = 2 ] || { echo "UNIT FAILED"; exit 4; }
P="GGML_CPU_REPACK_Q51=0+GGML_CPU_MMID_MULTI_Q51=0"; Q="GGML_CPU_REPACK_Q51=1+GGML_CPU_MMID_MULTI_Q51=0+GGML_CPU_REPACK_Q51_COLS"
declare -A V=([base]="$P" [aa]="$P" [multi]="GGML_CPU_REPACK_Q51=0" [rows]="GGML_CPU_REPACK_Q51=0+GGML_CPU_MMID_ROWS=2" [theirs]="$Q=1" [p2t0]="$Q=2+GGML_CPU_REPACK_Q51_TILE=0" [p2t4]="$Q=2+GGML_CPU_REPACK_Q51_TILE=4" [p4t0]="$Q=4+GGML_CPU_REPACK_Q51_TILE=0" [p4t1]="$Q=4+GGML_CPU_REPACK_Q51_TILE=1" [p4t4]="$Q=4+GGML_CPU_REPACK_Q51_TILE=4")
A=(base aa multi rows theirs p2t0 p2t4 p4t0 p4t1 p4t4)
for r in 1 2 3; do for ((i=0;i<${#A[@]};i++)); do a=${A[$(((i+3*(r-1))%${#A[@]}))]}; env ${V[$a]//+/ } "$T" bench "$TH" 1 1,2,4,64,512 2>/dev/null | sed "s/^RES/$a $r/" >> "$O/q51_micro.txt"; done; done
python3 -I - "$O/q51_micro.txt" > "$O/pick.txt" <<'P'
import sys, statistics as st, math
d = {}
for l in open(sys.argv[1]): a, r, w, us = l.split(); d.setdefault((a, int(w)), []).append(float(us))
W = sorted({k[1] for k in d}); A = list(dict.fromkeys(k[0] for k in d)); m = {k: st.median(v) for k, v in d.items()}
g = {a: math.exp(sum(math.log(m['base', w] / m[a, w]) for w in W) / len(W)) for a in A}
for a in A: print('MICRO %-7s' % a, ' '.join('%d:%.0fus(%.2fx)' % (w, m[a, w], m['base', w] / m[a, w]) for w in W), 'geomean %.3fx' % g[a])
print('PICKR', max(('multi', 'rows'), key=g.get)); print('PICKP', max((a for a in A if a[0] == 'p'), key=g.get))
P
cat "$O/pick.txt"; Y=$(awk '/^PICKR/{print $2}' "$O/pick.txt"); Z=$(awk '/^PICKP/{print $2}' "$O/pick.txt"); [ -n "$Y" ] && [ -n "$Z" ] || exit 5
python3 -u "$K/run_q51.py" "$B" "$O/srv_ab" --model "$M" --draft "$D" --text "$X" --threads "$TH" --rounds "$R" --cells "$C" --n-predict "$NP" --arms "base:$P,aa:$P,mine:${V[$Y]},theirs:${V[theirs]},both:${V[$Z]}" 2>&1 | tee "$O/server.txt"
grep -E '^(CLEAN|EXACT|REPACK_MIB|SUM)' "$O/server.txt" > "$O/server_sum.txt"
