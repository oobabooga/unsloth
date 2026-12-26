cd $WORKSPACE; export OV=temp/amd_H; B=$(git -C unsloth rev-parse 266dc5db22)
L=LFM2.5-24B-A2B-GGUF:LFM2.5-24B-A2B-UD-Q4_K_XL.gguf; Q3=Qwen3.6-35B-A3B-GGUF:Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
case $1 in
d1) bash temp/amd_submit.sh H-f1 temp/amd_H/declined2.diff thinking_probe 220 "--models $L --plan 32768/8192:towns/facts/code:1,2,3 --limit 700" $B;;
d2) bash temp/amd_submit.sh H-f2 temp/amd_H/declined2.diff thinking_probe 220 "--models $L --plan 4096:towns/facts/code:1,2,3~32768/8192:code/towns:4 --limit 700" $B;;
d3) bash temp/amd_submit.sh H-f3 temp/amd_H/declined2.diff thinking_probe 220 "--models $Q3 --plan 32768/8192/4096:code/commands:1,2,3 --limit 700" $B;;
esac
Q=Qwen3.5-4B-GGUF:Qwen3.5-4B-UD-Q4_K_XL.gguf; G=granite-4.1-3b-GGUF:granite-4.1-3b-UD-Q4_K_XL.gguf; M=Ministral-3-3B-Instruct-2512-GGUF:Ministral-3-3B-Instruct-2512-UD-Q4_K_XL.gguf; LL=Llama-3.2-3B-Instruct-GGUF:Llama-3.2-3B-Instruct-UD-Q4_K_XL.gguf
[ "$1" = e ] && bash temp/amd_submit.sh H-e2 temp/amd_H/sed.diff forms_probe 100 "--base-models $Q@0@6@sed=28,$LL@0@4@sed=28 --head-models $M@0@4@sed=28,$G@0@4@sed=28 --limit-min 60" $B
