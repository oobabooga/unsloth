# Muse 30B prompts: where the Vulkan time goes, and our ROCm package beside it (public packages)
G = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"; say(G, fetch("https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/" + G, os.path.join(W, G))[:16])
arm("mg_vk_ops", 0, (7500,), {"GGML_VK_PERF_LOGGER": "1"}, write=False, m=G)
for rnd in (0, 1):
    o = [("mg_vk", "vk", None), ("mg_roc", "roc", None)]
    for n, b, e in (o if rnd == 0 else o[::-1]): b in B and arm(n, rnd, (7500, 31000) if rnd == 0 else (7500,), e, b=b, write=False, m=G)
arm("mg_vk_nocoop", 0, (7500,), {"GGML_VK_DISABLE_COOPMAT": "1"}, write=False, m=G)
arm("mg_vk_nofa", 0, (7500,), None, fa="off", write=False, m=G)
