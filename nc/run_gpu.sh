#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# GPU job, one gfx1151 runner, correctness only (no timing): stock r14.2 (base) vs r14.2 + port of ggml-org#35314 (head),
# NemoChonk-Nano UD-Q4_K_XL. (1) greedy chat decode via llama-server + the GGUF chat template, 3 prompts x {natural stop,
# ignore_eos}, 192 tokens, arms base, head, base2 (A/A), kill (headtrace + GGML_CUDA_MM_SMALL_K_DISABLE=1), trace (headtrace
# + launch counter); (2) llama-completion raw prompt --ignore-eos 160 tokens, base/head/base2; (3) llama-perplexity KLD on a
# wikitext-2 slice, 16 chunks x ctx 512: base logits, then base2 (A/A), head, kill vs base.
set +e
W="$AMD_CI_WORK"; O="$W/out"; RR="$W/rocm"; J="$GITHUB_WORKSPACE/nc"; ROCM_VER=10.3.0a20261128; mkdir -p "$O" "$RR" "$W/bins"
log() { echo "[$(date +%T)] $*" | tee -a "$O/job.log"; }
tar xzf "$W/art/nc_bins.tar.gz" -C "$W/bins" || { log "no binaries"; exit 2; }
curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1
export LD_LIBRARY_PATH="$RR/lib:$RR/lib64:$RR/lib/llvm/lib"
log "start; $(free -g | sed -n 2p); $(df -h "$W" | tail -1)"
sha256sum "$J/wiki.txt" | tee -a "$O/job.log"
M="$W/models_nc"; mkdir -p "$M"; REV=230bd63684ec5070de38c6feecec8ce2767de429; B="https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/$REV/UD-Q4_K_XL"
F1="$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"; F2="$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf"
curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$F1" "$B/$(basename "$F1")" & p1=$!
curl -sfL --retry 5 -A "bench-fetch/1.0" -o "$F2" "$B/$(basename "$F2")" & p2=$!
wait $p1; wait $p2
printf '%s  %s\n%s  %s\n' acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d "$F1" c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4 "$F2" | sha256sum -c - | tee -a "$O/job.log" || { log "model sha mismatch"; exit 2; }
log "model ok; $(free -g | sed -n 2p)"
# arm -> binary dir + env
armbin() { case $1 in base|base2) echo base;; head) echo head;; kill|trace) echo headtrace;; esac; }
armenv() { case $1 in kill) echo "GGML_CUDA_MM_SMALL_K_DISABLE=1 GGML_CUDA_MM_SMALL_K_TRACE=1";; trace) echo "GGML_CUDA_MM_SMALL_K_TRACE=1";; *) echo "X_NC_ARM=$1";; esac; }
# (1) chat via llama-server
PORT=18431
for a in base head base2 kill trace; do
  bin="$W/bins/$(armbin $a)"; [ -x "$bin/llama-server" ] || { log "chat $a: no llama-server"; continue; }
  env $(armenv $a) "$bin/llama-server" -m "$F1" -ngl 99 -fa on -np 1 -c 4096 -b 2048 -ub 512 --seed 42 --host 127.0.0.1 --port $PORT \
    --no-webui --reasoning-format none > "$O/server_$a.log" 2>&1 < /dev/null & sp=$!
  ok=0; for i in $(seq 1 180); do curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && { ok=1; break; }; kill -0 $sp 2>/dev/null || break; sleep 2; done
  if [ $ok = 1 ]; then timeout 1500 python3 "$J/chat.py" $PORT "$O/chat_$a.json" >> "$O/job.log" 2>&1; log "chat $a rc=$?"; else log "chat $a: server not ready ($(tail -3 "$O/server_$a.log" | tr '\n' ' '))"; fi
  kill -INT $sp; for i in $(seq 1 30); do kill -0 $sp 2>/dev/null || break; sleep 1; done; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null
  grep -a 'MM_SMALL_K_TRACE total' "$O/server_$a.log" | sed "s/^/[$a] /" | tee -a "$O/job.log"
done
# (2) raw-prompt fallback, ignore EOS
PROMPT="Explain in three sentences why the sky is blue, then list the first five prime numbers."
for a in base head base2; do
  timeout 900 "$W/bins/$(armbin $a)/llama-completion" -m "$F1" -ngl 99 -fa on -no-cnv --temp 0 --top-k 1 --seed 42 -n 160 --ignore-eos -p "$PROMPT" > "$O/raw_$a.txt" 2> "$O/raw_$a.err" < /dev/null
  log "raw $a rc=$? md5 $(md5sum < "$O/raw_$a.txt" | cut -c1-12) bytes $(wc -c < "$O/raw_$a.txt")"
done
# (3) KLD on wikitext slice
PPL() { local a=$1; shift; env $(armenv $a) timeout 1800 "$W/bins/$(armbin $a)/llama-perplexity" -m "$F1" -ngl 99 -fa on -f "$J/wiki.txt" -c 512 --chunks 16 -b 512 -ub 512 "$@" > "$O/ppl_$a.log" 2>&1 < /dev/null; log "ppl $a rc=$?"; }
PPL base --kl-divergence-base "$W/kld_base.bin"
ls -la "$W/kld_base.bin" | tee -a "$O/job.log"
for a in base2 head kill; do PPL $a --kl-divergence-base "$W/kld_base.bin" --kl-divergence; done
for a in base base2 head kill; do
  log "== ppl $a: $(grep -a -E 'Final estimate|Mean PPL\(Q\)|Mean +KLD|Maximum KLD|99\.9% +KLD|Same top p|RMS Δp|MM_SMALL_K_TRACE total' "$O/ppl_$a.log" | tr -s ' ' | tr '\n' ';')"
done
rm -f "$W/kld_base.bin"
python3 - "$O" <<'EOF' | tee -a "$O/job.log"
import json, os, sys
O = sys.argv[1]
def ld(a):
    p = os.path.join(O, f"chat_{a}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
ref = ld("base")
for a in ("base2", "head", "kill", "trace"):
    x = ld(a)
    if ref is None or x is None:
        print(f"CHATCMP {a}: missing"); continue
    for r, y in zip(ref, x):
        t0, t1 = r["tokens"], y["tokens"]
        div = next((i for i, (u, v) in enumerate(zip(t0, t1)) if u != v), None)
        if div is None and len(t0) != len(t1): div = min(len(t0), len(t1))
        same = div is None and r["content"] == y["content"]
        extra = ""
        if div is not None and div < len(r["top2"]):
            extra = f" base_top2@div={r['top2'][div]} arm_top2@div={y['top2'][div] if div < len(y['top2']) else None}"
        print(f"CHATCMP {a} p{r['prompt']} ign={int(r['ignore_eos'])} ntok={len(t0)}/{len(t1)} stop={r['stop_type']}/{y['stop_type']} "
              f"{'IDENTICAL' if same else f'DIVERGE@{div}'}{extra}")
EOF
log "=== JOB DONE"
test -s "$O/chat_head.json" || test -s "$O/raw_head.txt"
