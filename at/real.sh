#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# part 2: real texts (one of articles, one of source code), distributions at the last 512 places. Reference = tile kernel forced (FP32 total), ub 512. noise = the same with ub 256;
# old = the matrix kernel with one FP16 sum, b8192 / b4096 / b2048 = FP32 total after that many cells, -256 = prompt chunks of 256
set +e; . "$GITHUB_WORKSPACE/at/env.sh"; M="$W/models_at"; mkdir -p "$M"
get() { curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$M/$1.gguf" "https://huggingface.co/unsloth/$2" && echo "$3  $M/$1.gguf" | sha256sum -c - | tee -a "$O/job.log"; }
get q35 Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-UD-Q4_K_XL.gguf b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7
get q3 Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q4_K_M.gguf f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a
k() { local n=$1 e=$2 fa=$3 ub=$4 w=$5 A=$6; ( [ -n "$e" ] && export "$e"; export AT_LOG=1; r $A fakld "$M/$m.gguf" $fa $ub $L 512 "$W/t.bin" "$W/ref.bin" $w ) > "$O/real_${m}_${L}_$n.log" 2>&1; log "$m $L $n rc=$? $(grep -aE '^ROW|^NOT|^decode' "$O/real_${m}_${L}_$n.log" | tr '\n' ';') $(grep -aoE 'AT_KERNEL (matrix|tile) launch [0-9]+ head [0-9]+ n_q 512' "$O/real_${m}_${L}_$n.log" | tail -1)"; }
for x in $1; do m=${x%:*}; L=${x#*:}; for t in wiki code; do [ -s "$W/$m.$t" ] || r old fakld "$M/$m.gguf" tok "$W/bins/texts/$t.txt" > "$W/$m.$t" 2> /dev/null; done
  python3 - "$W/$m.wiki" "$W/$m.code" "$W/t.bin" $L <<'P' || { log "tokens $x"; continue; }
import struct, sys
o = open(sys.argv[3], "wb"); L = int(sys.argv[4])
for p in sys.argv[1:3]: t = [int(v) for v in open(p).read().split()]; assert len(t) >= L, len(t); o.write(struct.pack("<%di" % L, *t[:L]))
P
  k ref AT_FORCE_TILE=1 on 512 write old; k noise AT_FORCE_TILE=1 on 256 read old; for a in old b8192 b4096 b2048; do k $a "" on 512 read $a; k $a-256 "" on 256 read $a; done; rm -f "$W/ref.bin"; done
rm -rf "${M:?}"; log "=== JOB DONE"
