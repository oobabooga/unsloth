# dec.py DIR TAG : greedy generate, plain inference: first call and settled token, 4 rows and 1, short and long prompt; tokens and the logits of the first new tokens are kept for a comparison between arms
import hashlib, json, os, sys, time; import unsloth, unsloth_zoo; from unsloth import FastModel as F; import torch; from transformers.generation.stopping_criteria import StoppingCriteriaList as SC
import torch._dynamo as td
if os.environ.get('RL'): td.config.recompile_limit = int(os.environ['RL'])
d, tag = sys.argv[1:3]; E = os.environ.get; card = torch.cuda.is_available(); sync = torch.cuda.synchronize if card else (lambda: None); NEW = int(E("NEW", 256)); LONG = int(E("LONG", 3000))
print("TREES", unsloth.__file__, unsloth_zoo.__file__, flush = True)
m, tok = F.from_pretrained(d, max_seq_length = LONG + NEW + 64, load_in_4bit = True, dtype = torch.bfloat16); F.for_inference(m)
T = []; call = SC.__call__
def stop(self, ids, scores, **k): sync(); T.append(time.perf_counter()); return call(self, ids, scores, **k)
SC.__call__ = stop; g = torch.Generator(); keep = {}
for r, (rows, prompt) in enumerate([(2, 200), (2, LONG), (2, LONG)]):
    g.manual_seed(rows * 10000 + prompt); ids = torch.randint(10, 30000, (rows, prompt), generator = g); ids = ids.cuda() if card else ids; T.clear()
    if card: torch.cuda.reset_peak_memory_stats()
    sync(); s = time.perf_counter()
    with torch.no_grad(): o = m.generate(input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = NEW, min_new_tokens = NEW, do_sample = False, return_dict_in_generate = True, output_logits = True)
    sync(); e = time.perf_counter(); h = min(16, NEW // 2); q = sorted((b - a) * 1e3 for a, b in zip(T[h:], T[h + 1:])); C = torch._dynamo.utils.counters
    keep[r] = (o.sequences.cpu(), torch.stack([x.float().cpu() for x in o.logits[:4]]))
    print("GEN", json.dumps(dict(tag = tag, r = r, rows = rows, prompt = prompt, whole = round(e - s, 2), first_token = round(T[0] - s, 2), second = round(T[1] - T[0], 2), ms = round(q[len(q) // 2], 3), low = round(q[len(q) // 10], 3), high = round(q[len(q) * 9 // 10], 3), peak = torch.cuda.max_memory_allocated() >> 20 if card else 0, tokens = hashlib.sha1(o.sequences.cpu().numpy().tobytes()).hexdigest()[:10], frames = C["frames"].get("ok"), graphs = C["stats"].get("unique_graphs"))), flush = True)
torch.save(keep, os.environ["KEEP"]); print("LIMIT", td.config.recompile_limit); print("DONE", flush = True); os._exit(0)
