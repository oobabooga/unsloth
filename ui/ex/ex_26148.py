import httpx
from huggingface_hub import hf_hub_download
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

sent, post, repo = [], httpx.Client.post, "unsloth/gemma-4-E2B-it-GGUF"
def spy(self, url, **kw):
    if str(url).endswith("/tokenize"): sent.append(len(kw["json"]["content"]))
    return post(self, url, **kw)
httpx.Client.post = spy
backend, chat = LlamaCppBackend(), []
backend.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=hf_hub_download(repo, "gemma-4-E2B-it-UD-Q4_K_XL.gguf"), n_ctx=32768))
for n in range(1, 13):
    chat += [{"role": role, "content": f"{role} {n}. " + "word " * 400} for role in ("user", "assistant")]
    sent.clear(); count = backend.count_chat_tokens(chat)
    if n % 4 == 0: print(f"{len(chat)} messages, {count} tokens: {sum(sent):,} characters sent to the tokenizer")
