#!/bin/bash
# sub.sh NAME ARMS PLAN [MODEL:FILE:THINK] [LIMIT]
cd "${WORKSPACE:?}"; Q=Qwen4-35B-A3B-GGUF:UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf:1
OV=temp/hcV bash temp/amd_submit.sh V-$1 temp/arms/S_none.diff fuse_probe 200 "--models ${4:-$Q} --arms $2 --plan $3 --limit ${5:-1200}" f4c80637f1d5be2aa0a14a2da864b866e5ad381e | grep -oE 'scaffold .*failed|V-[a-z0-9]+: [a-z]+' | head -1
echo "$(date +%m-%d\ %H:%M) $1 | $2 | $3 | ${4:-Qwen4} | ${5:-1200}" >> temp/hcV/jobs.txt
