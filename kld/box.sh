#!/bin/bash
# Quality of three Qwen4-35B-A3B files against Q8_0 on gfx1151: the published r14.2 ROCm build, 2 chunks of 8192 tokens, rows 4096 to 8190 of each (8190 positions). Public inputs, sha256 checked, no token.
# Fixed before the run: the token ids must equal ids.bin (the 12-20 run on another engine); UD-Q4_K_XL is the control (0.0282 there): outside 0.022 to 0.034 no number of this run is used.
set -u
W=${1:?workdir}; K="$(cd "$(dirname "$0")" && pwd)"; O=$W/out; mkdir -p $O $W/m $W/rocm
LOG=$O/box.log; log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN GH_TOKEN GITHUB_TOKEN; R=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad
dl() { local f=$W/m/$(basename $1); curl -fsSL --retry 8 --retry-all-errors --retry-delay 10 -C - -o "$f" "$R/$1" && echo "$2  $f" | sha256sum -c --quiet - && touch "$f.ok"; }
P=Qwen4-35B-A3B
log "disk $(df -h $W | tail -1 | awk '{print $4}') free, RAM $(free -g | awk '/Mem/{print $2" GB, "$7" free"}')"
[ $(df -BG --output=avail $W | tail -1 | tr -dc 0-9) -ge 150 ] || { log "FAILED: under 150 GB of free disk"; exit 2; }
A=app-b13171-mix-036ab38-linux-x64-rocm-gfx1151.tar.gz
curl -fsSL --retry 5 -o $W/$A https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/$A && echo "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b  $W/$A" | sha256sum -c --quiet - || { log "FAILED: build"; exit 2; }
tar xzf $W/$A -C $W/rocm; B=$W/rocm; export LD_LIBRARY_PATH=$B; $B/llama-server --version > $O/version.txt 2>&1; $B/llama-server --list-devices > $O/devices.txt 2>&1; log "$(grep -E 'ROCm[0-9]' $O/devices.txt | tr '\n' ';')"; grep -q ROCm0 $O/devices.txt || { log "FAILED: no ROCm device"; exit 2; }
( dl Q8_0/$P-Q8_0-00001-of-00002.gguf 6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04 & dl Q8_0/$P-Q8_0-00002-of-00002.gguf 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e & wait
  dl UD-Q4_K_XL/$P-UD-Q4_K_XL-00001-of-00002.gguf df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6 & dl UD-Q4_K_XL/$P-UD-Q4_K_XL-00002-of-00002.gguf 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 & wait
  dl UD-Q3_K_XL/$P-UD-Q3_K_XL-00001-of-00002.gguf 8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810 & dl UD-IQ3_XXS/$P-UD-IQ3_XXS-00001-of-00002.gguf baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30 & wait ) & DL=$!
for q in UD-Q3_K_XL UD-IQ3_XXS; do ln -s $P-UD-Q4_K_XL-00002-of-00002.gguf $W/m/$P-$q-00002-of-00002.gguf; done   # the same shard in all three files (same sha256)
need() { for f in "$@"; do while [ ! -e "$W/m/$f.ok" ]; do kill -0 $DL 2>/dev/null || { [ -e "$W/m/$f.ok" ] && break; log "FAILED: download $f"; exit 2; }; sleep 5; done; done; }
C="-c 8192 -b 8192 -ub 1024 --chunks 2 -fa on -ctk f16 -ctv f16 -t 16 --fit off -ngl 999 --load-mode none -lv 4"; REF=$W/ref.kld
need $P-Q8_0-00001-of-00002.gguf $P-Q8_0-00002-of-00002.gguf; log "Q8_0 is here"
timeout 3600 $B/llama-perplexity -m $W/m/$P-Q8_0-00001-of-00002.gguf -f $K/corpus.txt $C --kl-divergence-base $REF > $O/ppl_REF.log 2>&1; r=$?; log "reference rc=$r $(stat -c %s $REF) B $(grep 'Final estimate' $O/ppl_REF.log)"; [ $r = 0 ] || { tail -30 $O/ppl_REF.log; exit 2; }
python3 - $REF $K/ids.bin <<'P' | tee -a "$LOG"
import struct, sys
a = open(sys.argv[1], "rb").read(20 + 4 * 16384); b = open(sys.argv[2], "rb").read()
h = struct.unpack("<iii", a[8:20]); print("reference header", a[:8], h, "| token ids equal to the 12-20 run:", a[20:] == b[20:] and h == (8192, 248320, 2))
P
grep -q 'token ids equal to the 12-20 run: True' "$LOG" || { log "FAILED: other tokens than on 12-20"; exit 3; }
rm -f "${W:?}/m/$P-Q8_0-00001-of-00002.gguf" "${W:?}/m/$P-Q8_0-00002-of-00002.gguf"
RC=0
for q in UD-Q4_K_XL UD-Q3_K_XL UD-IQ3_XXS; do need $P-$q-00001-of-00002.gguf $P-UD-Q4_K_XL-00002-of-00002.gguf; t=$(date +%s)
  timeout 3600 $B/llama-perplexity -m $W/m/$P-$q-00001-of-00002.gguf $C --kl-divergence-base $REF --kl-divergence > $O/ppl_$q.log 2>&1; r=$?; [ $r = 0 ] || RC=1
  log "$q rc=$r $(( $(date +%s) - t )) s | $(grep -E 'Mean +(KLD|PPL)|Median +KLD|Maximum +KLD|99.0% +KLD|99% +KLD|Same top' $O/ppl_$q.log | tr -s ' ' | tr '\n' ';')"; rm -f "${W:?}/m/$P-$q-00001-of-00002.gguf"; done
python3 - $O <<'P' | tee -a "$LOG"
import re, sys
v = float(re.findall(r"Mean\s+KLD:\s+([\d.]+)", open(sys.argv[1] + "/ppl_UD-Q4_K_XL.log", errors="replace").read())[-1]); print("control UD-Q4_K_XL %.4f against 0.0282 on 12-20: %s" % (v, "OK" if 0.022 <= v <= 0.034 else "OUTSIDE, use no number of this run"))
P
rm -f "${REF:?}"; for f in $O/ppl_*.log; do gzip -9 -k $f; done; log "=== BOX DONE rc=$RC ==="; exit $RC
