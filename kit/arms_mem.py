# memory the machine still has with a server loaded (Gemma 4 E2B and 26B), ROCm and Vulkan; no speed is compared
Q = "gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf"; say(Q, fetch("https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/" + Q, os.path.join(W, Q)) == "2a1d26dfe6ea00a467940a5728316af6edb366bbdba950d65b85d232392fb658")
for b in ("roc", "vk"):
    arm("e2b_" + b, 0, (57000,), b=b); arm("g26_" + b, 0, (57000,), b=b, m=Q)
sysmem("end")
