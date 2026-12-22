#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# box.sh BIN_DIR OUT "THREADS" ["ISAS"] [ROUNDS]: miss-job and q8_0 microbench, rotated rounds, arms by env
D=$1; O=$2; TH=$3; ISAS=${4:-"avx2 avx512"}; R=${5:-3}; mkdir -p "$O"
{ date -u; uname -a; lscpu; free -g; uptime; } > "$O/host.txt" 2>&1
declare -A E=([base]="A=1" [aa]="A=1" [wide]="GGML_CPU_MMID_LOCAL_WIDE=1" [one]="GGML_CPU_MOE_ONE_PASS=1" [onepf]="GGML_CPU_MOE_ONE_PASS=1 GGML_CPU_MOE_ONE_PASS_PF=2" \
  [one1]="GGML_CPU_MOE_ONE_PASS=1 GGML_CPU_MOE_ONE_PASS_TASKS=1" [one2]="GGML_CPU_MOE_ONE_PASS=1 GGML_CPU_MOE_ONE_PASS_TASKS=2" [rows]="GGML_CPU_MMID_ROWS=1" [nomulti]="GGML_CPU_MMID_MULTI=0")
go() { # name arms args...
  local n=$1 arms=($2) k; shift 2
  for r in $(seq 1 $R); do k=${#arms[@]}
    for ((i=0;i<k;i++)); do a=${arms[$(((i+r-1)%k))]}
      env ${E[$a]} "$D/mbs_$ISA" "$@" 2>/dev/null | sed "s/^RES/RES cell=$n isa=$ISA arm=$a round=$r/" | tee -a "$O/res.txt" | tail -1 | cut -c1-200
    done; done; }
for ISA in $ISAS; do
  [ $ISA = avx512 ] && ! grep -q avx512_vnni /proc/cpuinfo && continue
  go q4gap  "base aa wide one onepf one1 one2" --gu Q4_K --down Q6_K --ths "$TH" --layers 12 --iters 14 --gap-us 300 --cells 1:1,1:2,1:3,1:5,1:8,3:2:1,3:4:2
  # other programs busy on 4 cores, for at most 15 min
  B=(); for i in 1 2 3 4; do timeout 900 python3 -c 'while True: pass' & B+=($!); done
  go q4busy "base aa wide one" --gu Q4_K --down Q6_K --ths "$TH" --layers 12 --iters 10 --gap-us 300 --cells 1:1,1:3,1:8
  kill "${B[@]}"; wait "${B[@]}" 2>/dev/null
  go q5     "base aa one onepf" --gu Q5_K --down Q5_K --ths "$TH" --layers 12 --iters 14 --gap-us 300 --cells 1:2,1:8,3:4:2
  go q4nogap "base aa wide one onepf" --gu Q4_K --down Q6_K --ths "$TH" --layers 12 --iters 14 --cells 1:2,1:8
  go gemma  "base aa one" --gu Q4_K --down Q5_1 --k 2816 --ff 704 --e 128 --merged 1 --glu geglu --ths "$TH" --layers 16 --iters 12 --gap-us 300 --cells 1:2,1:8,3:4:2
  go q51wide "base aa rows nomulti" --gu Q5_1 --down Q5_1 --k 2816 --ff 704 --e 128 --ths "$TH" --layers 6 --iters 3 --cells 1:8,3:8:4,32:8,128:8,512:8
  go q8wide "base aa rows nomulti" --gu Q8_0 --down Q8_0 --ths "$TH" --layers 6 --iters 3 --cells 1:8,3:8:4,32:8,128:8,512:8
done
echo DONE | tee -a "$O/res.txt"; uptime
