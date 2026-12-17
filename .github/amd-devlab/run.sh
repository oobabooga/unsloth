#!/usr/bin/env bash
# One sd-cli render. usage: run.sh LABEL BIN SIZE [extra sd-cli args...]; env vars set by the caller pass through.
set -u
LABEL=$1 BIN=$2 SIZE=$3; shift 3
O="$OUT/$LABEL"
PROMPT='A bold retro travel poster. A sleek fictional concept car, low and wide with chrome accents,
speeding along an empty coastal highway under a clear blue sky. Large clean text reading
"UNSLOTH MOTORS" across the top and "BUILT FOR THE OPEN ROAD" in smaller letters below.
Flat vector illustration, warm sun, crisp lettering, strong contrast.'
ARGV=("$BIN" --diffusion-model "$DIT" --vae "$VAE" --llm "$TE" -p "$PROMPT"
      -W "$SIZE" -H "$SIZE" --steps 6 --cfg-scale 1.0 --sampling-method euler --sigmas minimax-h3-image
      --rng cpu -s 1234 -o "$O.png" -v "$@")
{ env | grep -E '^(GGML_|HIP_|HSA_|RADV_|SD_)' | sort; printf '%q ' "${ARGV[@]}"; echo; } > "$O.argv"
t0=$(date +%s)
LD_LIBRARY_PATH="$(dirname "$BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" timeout 3600 "${ARGV[@]}" > "$O.log" 2>&1
rc=$?
echo "$LABEL rc=$rc wall=$(( $(date +%s) - t0 ))s" | tee -a "$OUT/runs.txt"
grep -E -i "using .* backend|device|sampling completed|decode.*completed|generate_image completed|error|fail|nan|inf\b" "$O.log" | head -25
[ $rc = 0 ] || tail -30 "$O.log"
true
