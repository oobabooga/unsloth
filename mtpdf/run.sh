#!/bin/bash
# run.sh: gfx1151 Linux (Strix Halo, unified memory). Public Unsloth prebuilt b13069-mix-eb52623 (ROCm gfx1151 + Vulkan, sha256 =
# GitHub digest) and public GGUFs (anonymous, sha256 = HF LFS). (1) MTP old head vs new head, ROCm then Vulkan; (2) DFlash2 draft
# length vs MTP n2, ROCm then Vulkan. Writes only under $AMD_CI_WORK. No token is used.
set +e
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
W="$AMD_CI_WORK"; J="$GITHUB_WORKSPACE/mtpdf"; O="$W/out"; M="$W/m"; mkdir -p "$O" "$M/new" "$M/old" "$M/df"
{ echo "runner ${RUNNER_NAME:-?}"; uname -a; nproc; free -m | head -2; grep -m1 "model name" /proc/cpuinfo
  R0=$(command -v rocminfo || echo /opt/rocm/bin/rocminfo); "$R0" 2>/dev/null | grep -m3 -E "Marketing Name|gfx1"; df -h "$W" | tail -1
  ls /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ 2>/dev/null; } > "$O/diag.txt" 2>&1
cat "$O/diag.txt"
fetch() {  # kind path sha dest
  local k=$1 p=$2 s=$3 d=$4 u f
  if [ $k = gh ]; then u=https://github.com/unslothai/llama.cpp/releases/download/$p; f=$W/$(basename $p)
  else local r=$(echo $p | cut -d/ -f1-2) rev=$(echo $p | cut -d/ -f3) rest=$(echo $p | cut -d/ -f4-)
       u=https://huggingface.co/$r/resolve/$rev/$rest; f=$M/$d/$(basename $rest); fi
  curl -fL --retry 8 --retry-delay 10 -sS -o "$f" "$u" || { echo "DL_FAIL $p"; return 1; }
  local h=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$h" = "$s" ] && echo "SHA_OK $p" || { echo "SHA_BAD $p $h want $s"; return 1; }
  if [ $k = gh ]; then mkdir -p "$W/$d" && tar xzf "$f" -C "$W/$d" && rm -f "$f"; fi
}
t0=$(date +%s); pids=()
while IFS=$'\t' read -r k p s d; do fetch $k $p $s $d > "$O/dl_$(echo $p | md5sum | cut -c1-8).log" 2>&1 & pids+=($!); done < "$J/files.tsv"
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
cat "$O"/dl_*.log | tee "$O/downloads.txt"; echo "downloads rc=$rc in $(( $(date +%s) - t0 )) s" | tee -a "$O/downloads.txt"
[ $rc = 0 ] || { echo "FATAL: download / sha"; exit 2; }
ln -f "$M/new/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" "$M/old/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
python3 -I "$J/detect_mtp_version.py" "$M/new/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" "$M/old/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" | tee "$O/detect.txt"
NEW=$M/new/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf; OLD=$M/old/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
for b in rocm vulkan; do
  S=$(find "$W/bin_$b" -name llama-server -type f | head -1); export LD_LIBRARY_PATH=$(dirname "$S")
  { "$S" --version 2>&1 | tail -2; "$S" --list-devices 2>&1 | tail -4; } | tee "$O/bin_$b.txt"
done
for b in rocm vulkan; do
  S=$(find "$W/bin_$b" -name llama-server -type f | head -1); export LD_LIBRARY_PATH=$(dirname "$S")
  echo "=== old/new $b $(date -u +%T)"; MTPB_NOUT=512 python3 -u "$J/onrun.py" --bin "$S" --new "$NEW" --old "$OLD" --out "$O/on_$b" > "$O/on_$b.log" 2>&1
  tail -12 "$O/on_$b.log"
done
for b in rocm vulkan; do
  S=$(find "$W/bin_$b" -name llama-server -type f | head -1); export LD_LIBRARY_PATH=$(dirname "$S")
  echo "=== dflash2 $b $(date -u +%T)"
  python3 -u "$J/sweepdev.py" --bin "$S" --model "$NEW" --dq8 "$M/df/dflash-Qwen4-35B-A3B-Q8_0.gguf" --dq4 "$M/df/dflash-Qwen4-35B-A3B-Q8_0.gguf" \
    --out "$O/df_$b" --arms MTP-n2,DF8-n2,DF8-n3,DF8-n5,DF8-n7,AA-DF8-n3 --rounds 2 > "$O/df_$b.log" 2>&1
  tail -14 "$O/df_$b.log"
done
echo "=== RUN DONE ==="
test -s "$O/on_rocm/p/rows.jsonl"
