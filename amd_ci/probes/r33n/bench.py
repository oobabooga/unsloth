"""Studio's own load code with a real llama-server: a chat, the model unloaded and loaded again as a picture swap does, the next message.
bench.py TREE GGUF TOKENS ARM(live|swap) CTX [LABEL]"""
import hashlib, json, logging, os, re, sys, time, urllib.request
logging.basicConfig(level = logging.WARNING); TREE, GGUF, N, ARM, CTX = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]); LABEL = sys.argv[6] if len(sys.argv) > 6 else ""
sys.path.insert(0, os.path.join(TREE, "studio", "backend"))
from core.inference import llama_cpp as L, llama_keepwarm as kw
assert os.path.realpath(L.__file__).startswith(os.path.realpath(TREE) + os.sep), L.__file__
b = L.LlamaCppBackend(); R = {"label": LABEL, "arm": ARM, "gguf": os.path.basename(GGUF), "asked_tokens": N}
intent = L.GgufLoadIntent(model_identifier = GGUF, gguf_path = GGUF, n_ctx = CTX, **json.loads(os.environ.get("INTENT") or "{}"))
hdr = lambda: {"Content-Type": "application/json", **(b._auth_headers or {})}
def get(p):
    try: return urllib.request.urlopen(urllib.request.Request(b.base_url + p, headers = hdr()), timeout = 20).read().decode()
    except Exception as e: return repr(e)
def load():
    t = time.time(); assert b.load_model(intent); kw.note_model_loaded(b); return round(time.time() - t, 2)
def ask(m, n = 40):
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(b.base_url + "/v1/chat/completions", json.dumps({"messages": m, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "logprobs": True, "top_logprobs": 5}).encode(), hdr()), timeout = 900)); x = r["timings"]
    LP[:] = [{t["token"]: round(t["logprob"], 3) for t in c["top_logprobs"]} for c in ((r["choices"][0].get("logprobs") or {}).get("content") or [])]
    return r["choices"][0]["message"]["content"] or "", {"read": x["prompt_n"], "cached": x.get("cache_n"), "first_token_s": round(x["prompt_ms"] / 1000, 2), "wall_s": round(time.time() - t, 2)}
LP = []; QA = lambda: [[q, 7 * q, q % 13, ask(m + [{"role": "user", "content": f"Which shelf holds box {7 * q}? Answer with the shelf number only."}], 12)[0]] for q in [int(k * len(words) / 13) for k in (0.02, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.98)]] if os.environ.get("QA") else None
story = " ".join(f"Note {i}: the {c} box number {i * 7} was moved to shelf {i % 13} by worker {i % 5}." for i, c in enumerate(["red", "blue", "green", "grey"] * (N // 80 + 1)))
words = story.split(" "); story = " ".join(words[: max(40, int(N / 1.62))])
R["load_s"] = load(); R.update(checkpoints = b._slot_ctx_checkpoints, window = b._sliding_window, swa_full = b._swa_full, slots = b.effective_parallel_slots, ctx = b._effective_context_length, mtp = b._mtp_draft_path is not None, build = b.probe_build_number(b._slot_save_binary[0]))
first = "These are my notes. " + story + " Which shelf holds box 7?"; PIC = os.environ.get("PICTURE")
if PIC: import base64; first = [{"type": "text", "text": first}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(open(PIC, "rb").read()).decode()}}]
m = [{"role": "user", "content": first}]; turns = []
for q in ("Who moved box 14?", "What is in the picture?" if PIC else "Name two colours of the boxes.", None):
    a, x = ask(m); turns.append(x); m += [{"role": "assistant", "content": a}] + ([{"role": "user", "content": q}] if q else [])
R["turns"] = turns; nxt = m + [{"role": "user", "content": "Now make it a winter night. And which shelf holds box 21?"}]
R["slots_now"] = b._slot_tokens() if hasattr(b, "_slot_tokens") else b._slot_cached_tokens()
if hasattr(b, "_slots_quicker_to_read_again"):
    rate = b._prompt_tokens_per_s(); R["prompt_rate"] = rate and round(rate, 1); R["rule_skips"] = sorted(b._slots_quicker_to_read_again(R["slots_now"] or {}))
    held = b._slot_checkpoints_held; R["checkpoint_bytes"] = held and round(sum(held[1].values())); ct = max(b._effective_cache_types, key = L._kv_bytes_per_elem); R["kv_estimate"] = sum(b._estimate_kv_cache_bytes(n, ct, swa_full = b._swa_full, n_ubatch = b._n_ubatch, flash_attn = b._flash_attn_enabled) for n in (R["slots_now"] or {}).values())
    if os.environ.get("FORCE_SAVE"): b._slots_quicker_to_read_again = lambda *_: set()
if ARM == "live":
    a1, x = ask(nxt); R["next"] = x; R["top"] = list(LP); a2, y = ask(nxt); R["same_twice"] = a1 == a2; R["answer"] = a1; R["qa"] = QA()
else:
    t = time.time(); kv = b.save_slots_for_resume(); R["save_s"] = round(time.time() - t, 2); R["file_bytes"] = kw._resume_bytes(kv) if kv else None; R["saved"] = [e["n_saved"] for e in kv["slots"]] if kv else None
    if kv: kw.stash_unload_kv(kv)
    b.unload_model()
    orig = b.restore_slots_for_resume
    def timed(man): t = time.time(); orig(man); R["restore_s"] = round(time.time() - t, 2)
    b.restore_slots_for_resume = timed
    R["reload_s"] = load(); R["answer"], R["next"] = ask(nxt); R["top"] = list(LP); R["qa"] = QA()
    if os.environ.get("AFTER"): R["after"] = ask(nxt + [{"role": "assistant", "content": R["answer"]}, {"role": "user", "content": "And box 28?"}])[1]
R["log"] = [l[-150:] for l in open(b._llama_log_path, errors = "replace") if re.search(r"checkpoint\(s\)|draft state|unable to restore|lack of cache", l, re.I)][-6:] if getattr(b, "_llama_log_path", None) and os.path.exists(b._llama_log_path) else None
b.unload_model(); R["answer_sha"] = hashlib.sha256(R["answer"].encode()).hexdigest()[:10]; print("R33N", json.dumps(R), flush = True)
