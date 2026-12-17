#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# job93.sh (o1 r75, row 93): Inkling-2-Mini HIP decode, 74a GGML_CUDA_DEPTH_MIX_NORM_ANY=1 stacked with r28 GGML_CUDA_DEPTH_MIX_WIDE=1.
# One binary (r13h release source b13171-mix-3671491 + 28-depth-mix-wide-prompt + 74a-depth-mix-norm-any, HIP), arms by env only:
#   B = none, B2 = none (A/A), N = NORM_ANY=1, W = WIDE=1, NW = both.
# Gates in order (the summary stops at the first FAIL): 0 A/A probe (>2% = BADHOST), 1 CPU gate test, 2 op tests per arm,
# 3 engagement (DEBUG lines), 4 SHADOW compare (info), 5 KLD ub1 + ub8 vs B, 6 greedy text, 7 llama-bench tg128 x5 arms x3 rotated
# rounds, 8 (STUDIO=1) Studio DSpark argv qbench B / NW / B_aa d0,d16k,chat x3. Portable: DEGIMA pod (bash) and AMD CI runner.
# env: BIN (bins + libs), MDIR (Inkling-2-Mini-UD-Q4_K_XL.gguf [+ dspark-Inkling-2-Mini-Q8_0.gguf]), WIKI (wiki.test.raw), OUT, DEV,
#      KIT (dir of this script: qbench.py, prompts.json, studio_argv_<DEV>.json, summ93.py), STUDIO=0|1, ROUNDS=3, EXTRA_LD (ROCm libs)
#      FAKE=1: dry run (BIN holds fake binaries; skips sleeps)
set -u
: "${BIN:?}" "${MDIR:?}" "${WIKI:?}" "${OUT:?}" "${DEV:?}"; KIT=${KIT:-$(cd "$(dirname "$0")" && pwd)}
ROUNDS=${ROUNDS:-3}; STUDIO=${STUDIO:-0}; NGL=${NGL:-99}
M=$MDIR/Inkling-2-Mini-UD-Q4_K_XL.gguf
mkdir -p "$OUT"/{ops,eng,shadow,kld,greedy,bench,studio}
export LD_LIBRARY_PATH="$BIN${EXTRA_LD:+:$EXTRA_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
log() { echo "[job93 $(date -u +%T)] $*" | tee -a "$OUT/job93.log"; }
armenv() { case $1 in
  B|B2) echo "";; N) echo "GGML_CUDA_DEPTH_MIX_NORM_ANY=1";; W) echo "GGML_CUDA_DEPTH_MIX_WIDE=1";;
  NW) echo "GGML_CUDA_DEPTH_MIX_NORM_ANY=1 GGML_CUDA_DEPTH_MIX_WIDE=1";; *) echo "BADARM";; esac; }
# never inherit a switch from the caller
unset GGML_CUDA_DEPTH_MIX_NORM_ANY GGML_CUDA_DEPTH_MIX_WIDE GGML_CUDA_DEPTH_MIX_WIDE_PROMPT GGML_CUDA_DISABLE_DEPTH_MIX_NORM_FUSION \
      GGML_CUDA_DEPTH_MIX_SHADOW GGML_CUDA_DEPTH_MIX_DEBUG GGML_CUDA_DISABLE_GRAPHS
run() { local a=$1; shift; env $(armenv $a) "$@"; }
bench() { # bench ARM OUTJSON [extra env...]
  local a=$1 o=$2; shift 2
  env $(armenv $a) "$@" "$BIN/llama-bench" -m "$M" -ngl $NGL -fa 1 -p 0 -n 128 -r 5 -o json > "$o" 2> "${o%.json}.err"
}
tsof() { python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%.3f" % [r for r in d if r.get("n_gen",0)>0][0]["avg_ts"])' "$1" 2>/dev/null || echo 0; }
T0=$(date +%s)
log "DEV=$DEV BIN=$BIN M=$M ROUNDS=$ROUNDS STUDIO=$STUDIO"
{ "$BIN/llama-server" --version 2>&1 | head -3; (command -v rocminfo >/dev/null && rocminfo 2>/dev/null | grep -m4 -E 'Marketing Name|Name: +gfx'); \
  for f in "$BIN"/libggml-hip.so* "$BIN"/libllama.so*; do [ -f "$f" ] && md5sum "$f"; done; \
  grep -a -c GGML_CUDA_DEPTH_MIX_NORM_ANY "$BIN"/libggml-hip.so* 2>/dev/null | sed 's/^/NORM_ANY strings: /'; \
  grep -a -c GGML_CUDA_DEPTH_MIX_WIDE "$BIN"/libggml-hip.so* 2>/dev/null | sed 's/^/WIDE strings: /'; } > "$OUT/probe.txt" 2>&1
cat "$OUT/probe.txt" | tee -a "$OUT/job93.log"
# ---- 0. A/A probe: B twice back to back; > 2% = BADHOST (one retry of the whole job allowed by the caller)
bench B "$OUT/bench/probe_a.json"; bench B "$OUT/bench/probe_b.json"
pa=$(tsof "$OUT/bench/probe_a.json"); pb=$(tsof "$OUT/bench/probe_b.json")
pr=$(python3 -c "a,b=$pa,$pb; print('%.4f' % (abs(b/a-1) if a>0 and b>0 else 9))")
log "A/A probe tg128 $pa vs $pb -> |d| $pr"
if python3 -c "import sys; sys.exit(0 if $pr > 0.02 else 1)"; then echo "A/A probe $pa vs $pb ($pr > 0.02)" > "$OUT/BADHOST"; log "BADHOST"; exit 4; fi
# ---- 1. CPU gate test
"$BIN/test-depth-mix-norm-gate" > "$OUT/ops/gate.log" 2>&1; log "gate test rc=$? $(tail -1 "$OUT/ops/gate.log")"
# ---- 2. op tests per arm (DEPTH_MIX_FUSE = fused chains incl. r28's odd-stack / 4-query cases; DEPTH_MIX = the op itself)
for a in B N W NW; do for o in DEPTH_MIX_FUSE DEPTH_MIX; do
  run $a "$BIN/test-backend-ops" -b ROCm0 -o $o > "$OUT/ops/${a}_$o.log" 2>&1; echo "rc=$?" >> "$OUT/ops/${a}_$o.log"
  log "ops $a $o: $(grep -E 'tests passed' "$OUT/ops/${a}_$o.log" | tail -1) $(grep -c FAIL "$OUT/ops/${a}_$o.log") FAIL lines"
done; done
# ---- 3. engagement: graphs off so every token runs the fusion loop; -n 4 (+1 warmup); -v for the one-time INFO line
for a in B N W NW; do
  run $a env GGML_CUDA_DEPTH_MIX_DEBUG=1 GGML_CUDA_DISABLE_GRAPHS=1 "$BIN/llama-bench" -m "$M" -ngl $NGL -fa 1 -p 0 -n 4 -r 1 -v > "$OUT/eng/$a.out" 2> "$OUT/eng/$a.log"
  log "eng $a: fused $(grep -c ': fused ' "$OUT/eng/$a.log") pre>0 $(grep -c -E 'pre [12] post' "$OUT/eng/$a.log") post>0 $(grep -c -E 'post [12]$' "$OUT/eng/$a.log") nq4 $(grep -c -E ', nq 4,' "$OUT/eng/$a.log") info $(grep -c 'depth mix norms fused on cc' "$OUT/eng/$a.log")"
done
# ---- 4. SHADOW compare (graphs off; fused kernel into scratch vs separate ops, bytes compared per chain output)
for a in N NW; do
  run $a env GGML_CUDA_DEPTH_MIX_SHADOW=1 GGML_CUDA_DEPTH_MIX_DEBUG=1 GGML_CUDA_DISABLE_GRAPHS=1 "$BIN/llama-bench" -m "$M" -ngl $NGL -fa 1 -p 0 -n 16 -r 1 > "$OUT/shadow/$a.out" 2> "$OUT/shadow/$a.log"
  log "shadow $a: $(grep -c '^depth_mix_shadow' "$OUT/shadow/$a.log") checks, $(grep -E '^depth_mix_shadow' "$OUT/shadow/$a.log" | grep -v -c ': 0/') with differing bytes"
done
# ---- 5. KLD vs B logits, same binary: ub1 (decode path) and ub8 (verify-size path, r28 T <= 8)
for ub in 1 8; do
  ch=$([ $ub = 1 ] && echo 4 || echo 16); base="$OUT/kld/base_ub$ub.bin"
  P=("$BIN/llama-perplexity" -m "$M" -f "$WIKI" -ngl $NGL -fa on -c 1024 -b 1024 -ub $ub --chunks $ch)
  run B "${P[@]}" --kl-divergence-base "$base" > "$OUT/kld/B_ub$ub.log" 2>&1
  for a in B2 N W NW; do run $a "${P[@]}" --kl-divergence-base "$base" --kl-divergence > "$OUT/kld/${a}_ub$ub.log" 2>&1
    log "kld ub$ub $a: $(grep -E 'Mean +KLD' "$OUT/kld/${a}_ub$ub.log" | tail -1) | $(grep -E 'Same top p' "$OUT/kld/${a}_ub$ub.log" | tail -1)"; done
  rm -f "$base"
done
# ---- 6. greedy text, spec off, 3 prompts x 256 tokens, token ids compared
for a in B B2 N W NW; do
  port=$((18500 + RANDOM % 400))
  run $a "$BIN/llama-server" -m "$M" -ngl $NGL -fa on -c 4096 -np 1 --jinja --port $port --host 127.0.0.1 --no-warmup > "$OUT/greedy/srv_$a.log" 2>&1 &
  sp=$!; ok=0; for i in $(seq 300); do curl -s 127.0.0.1:$port/health 2>/dev/null | grep -q '"ok"' && { ok=1; break; }; sleep 1; done
  if [ $ok = 1 ]; then python3 - "$port" "$OUT/greedy/$a.json" <<'PY'
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
P = ["Write a short story about a lighthouse keeper who finds a map in a bottle.",
     "Explain, step by step, how a hash table handles collisions, with a small Python example.",
     "List ten facts about the history of the printing press, one per line."]
res = []
def post(path, body):
    rq = urllib.request.Request("http://127.0.0.1:%s%s" % (port, path), json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(rq, timeout=900))
for p in P:
    prompt = post("/apply-template", {"messages": [{"role": "user", "content": p}]})["prompt"]
    body = {"prompt": prompt, "n_predict": 256, "temperature": 0, "top_k": 1, "seed": 1, "return_tokens": True, "cache_prompt": False}
    r = post("/completion", body)
    res.append({"tokens": r.get("tokens") or [], "content": r.get("content", "")})
json.dump(res, open(out, "w"))
PY
  else echo "server $a never healthy" >> "$OUT/greedy/FAILED"; fi
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  log "greedy $a: $( [ -s "$OUT/greedy/$a.json" ] && md5sum < "$OUT/greedy/$a.json" | cut -c1-12 || echo none)"
done
# ---- 7. llama-bench tg128 -r 5, five arms, order rotated per round
ARMS=(B N W NW B2)
for r in $(seq 0 $((ROUNDS - 1))); do
  for k in 0 1 2 3 4; do a=${ARMS[$(((k + r) % 5))]}
    bench $a "$OUT/bench/r${r}_$a.json"; log "bench r$r $a tg128 $(tsof "$OUT/bench/r${r}_$a.json")"; done
done
# ---- 8. Studio DSpark argv (pod only; R9700 HIP = Studio's route with UNSLOTH_RDNA4_VULKAN=0, Windows RDNA4, 9060 XT 16 GB)
if [ "$STUDIO" = 1 ]; then
  python3 - "$KIT/studio_argv_$DEV.json" "$BIN" "$MDIR" "$KIT/prompts.json" "$OUT/studio/plan.json" "$ROUNDS" <<'PY'
import json, sys
src, b, mdir, prompts, out, rounds = sys.argv[1:]
s = json.load(open(src))
argv = [x.replace("@MDIR@", mdir) for x in s["argv"]]
arms = []
for name, extra in (("B", {}), ("NW", {"GGML_CUDA_DEPTH_MIX_NORM_ANY": "1", "GGML_CUDA_DEPTH_MIX_WIDE": "1"}), ("B_aa", {})):
    env = dict(s.get("env", {})); env["LD_LIBRARY_PATH"] = b; env.update(extra)
    arms.append({"name": name, "cmd": [b + "/llama-server", "-m", mdir + "/Inkling-2-Mini-UD-Q4_K_XL.gguf", "--host", "127.0.0.1", "--port", "18431"] + argv,
                 "port": 18431, "ready_s": 1800, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, "env": env, "pre": None})
json.dump({"prompts": prompts, "rounds": int(rounds), "arms": arms}, open(out, "w"), indent=1)
PY
  python3 -u "$KIT/qbench.py" run "$OUT/studio/plan.json" "$OUT/studio" --scen d0,d16k,chat > "$OUT/studio/qbench.log" 2>&1
  log "studio qbench rc=$? rows $(wc -l < "$OUT/studio/rows.jsonl" 2>/dev/null) ok $(grep -c '"status": "ok"' "$OUT/studio/rows.jsonl" 2>/dev/null)"
  if ! grep -q '"status": "ok"' "$OUT/studio/rows.jsonl" 2>/dev/null && [ -f "$MDIR/dspark-Inkling-2-Mini-Q8_0_Old.gguf" ]; then
    # the mainline head never served on this binary: Studio's previous AMD plan (_Old head), recorded as such
    mv "$OUT/studio" "$OUT/studio_mainline_failed"; mkdir -p "$OUT/studio"
    sed 's/dspark-Inkling-2-Mini-Q8_0.gguf/dspark-Inkling-2-Mini-Q8_0_Old.gguf/' "$OUT/studio_mainline_failed/plan.json" > "$OUT/studio/plan.json"
    python3 -u "$KIT/qbench.py" run "$OUT/studio/plan.json" "$OUT/studio" --scen d0,d16k,chat > "$OUT/studio/qbench.log" 2>&1
    log "studio qbench (_Old head fallback) rc=$? rows $(wc -l < "$OUT/studio/rows.jsonl" 2>/dev/null)"
  fi
  for a in B NW; do log "studio $a engagement: info $(cat "$OUT"/studio/srv_${a}_r*.log 2>/dev/null | grep -c 'depth mix norms fused on cc')"; done
fi
log "job93 done in $(( $(date +%s) - T0 )) s"
python3 "$KIT/summ93.py" "$OUT" | tee "$OUT/SUMMARY.md" | tail -40
echo "=== JOB93 EXIT 0 ==="
