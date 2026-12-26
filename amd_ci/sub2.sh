cd $WORKSPACE; export OV=temp/amd_H; B=$(git -C unsloth rev-parse 266dc5db22)
L=LFM2.5-24B-A2B-GGUF:LFM2.5-24B-A2B-UD-Q4_K_XL.gguf; Q3=Qwen3.6-35B-A3B-GGUF:Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
case $1 in
d1) bash temp/amd_submit.sh H-d1 temp/amd_H/declined.diff thinking_probe 220 "--models $L --plan 32768/8192:towns/facts/code:1,2,3 --limit 700" $B;;
d2) bash temp/amd_submit.sh H-d2 temp/amd_H/declined.diff thinking_probe 220 "--models $L --plan 4096:towns/facts/code:1,2,3~32768/8192:code/towns:4 --limit 700" $B;;
d3) bash temp/amd_submit.sh H-d3 temp/amd_H/declined.diff thinking_probe 220 "--models $Q3 --plan 32768/8192/4096:code/commands:1,2,3 --limit 700" $B;;
esac
