"""Offline, no chat model: when is what the look-up finds good enough to show it unasked? Studio's own archive and search; chats of LongMemEval turns with facts told in them. Even chats choose, odd chats report."""
import json, math, os, random, re, sys, tempfile, time, statistics as st
H = os.path.dirname(os.path.abspath(__file__)); os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="gate_"); os.environ["RAG_ARCHIVE_EMBED_MAX_CHUNKS"] = "100000"; os.environ.setdefault("RAG_EMBED_BACKEND", "sentence-transformers"); sys.path.insert(0, os.environ["STUDIO_BACKEND"]); sys.path.insert(1, H); find = lambda n: next(p for p in (os.path.join(H, n), n) if os.path.exists(p))
from huggingface_hub import hf_hub_download
from core.rag import conversation_archive as A, retrieval as R, store as S, config as K, embeddings as E
from storage import rag_db, studio_db
from say import OTHER, SAME, CHANGED
P = json.load(open(find("public_questions.json"))); rep = "xiaowu0162/longmemeval-cleaned"; ALL = json.load(open(hf_hub_download(rep, "longmemeval_s_cleaned.json", repo_type="dataset", revision=P["revisions"][rep]), encoding="utf-8")); used = set(P["B"]["longmemeval"]); ALL = [d for d in ALL if d["question_id"] not in used]   # set B stays closed
TALK = ["Thanks, that helps a lot.", "Great, thank you!", "Ok, and now something else.", "How are you today?", "Good morning!", "Can you say that shorter?", "Why?", "That is not what I meant.", "Write a haiku about rain.", "What is 17 times 6?", "What is the capital of Norway?", "How many legs does a spider have?", "Translate good evening into Spanish.", "Tell me a joke.", "What is the tallest mountain in Europe?", "Write a short thank-you note to a colleague.", "How do I boil an egg?", "Who wrote Faust?", "Explain photosynthesis in two sentences.", "Give me three names for a cat.", "What should I cook tonight?", "Is it going to rain?", "Please continue.", "Fix the grammar: he go to school.", "What does HTTP stand for?", "Which month comes after March?", "I am tired today.", "Let us talk about football.", "Sort these words: pear, apple, fig.", "Make a table with two columns."]
def words(q): t = list(dict.fromkeys(S._TOKEN.findall(q.lower()))); return [x for x in t if x not in S._ARCHIVE_STOPWORDS]
stem = lambda w: w[:-1] if len(w) > 3 and w.endswith("s") else w
ROWS = []; T0 = time.time()
for k in range(80):
    r = random.Random(f"gate{k}"); d = r.choice(ALL)["haystack_sessions"]; fill = []; n = 0; size = 8192 if k % 4 < 2 else 32768
    for i in r.sample(range(len(d)), len(d)):
        ses = [dict(role=t["role"], content=t["content"]) for t in d[i] if (t["content"] or "").strip()]; ses = ses[1:] if ses and ses[0]["role"] == "assistant" else ses; ses = ses[:len(ses) // 2 * 2]
        if any(x["role"] != ("user", "assistant")[j % 2] for j, x in enumerate(ses)): continue
        fill += ses; n += sum(len(x["content"]) // 4 for x in ses)
        if n > size * 1.3: break
    cut = max(2, len(fill) - 6); late = fill[cut:]; fill = fill[:cut]; o, s, c = OTHER[k % 40], SAME[k % 16], CHANGED[k % 16]; told = [o[0], s[0], c[0], c[1]]; at = sorted(r.sample(range(len(fill) // 2), min(4, len(fill) // 2))); order = [c[0], o[0], s[0], c[1]]; hist = []
    for p in range(len(fill) // 2):
        if p in at: hist += [dict(role="user", content=order[at.index(p)]), dict(role="assistant", content="Noted.")]
        hist += fill[2 * p:2 * p + 2]
    tid = f"g{k}"; studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
    for i, m in enumerate(hist): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": i + 2})
    A.archive_turns(tid, hist, branch=hist); conn = rag_db.get_connection(); scope = S.conversation_archive_scope(tid); model = K.effective_embedding_model(); rows = {x["id"]: x["text"] for x in conn.execute("SELECT id, text FROM chunks WHERE scope=?", (scope,))}; tok = {i: {stem(w) for w in S._TOKEN.findall(t.lower())} for i, t in rows.items()}; N = len(rows)
    asks = [("other words", o[1], [o[0]]), ("same words", s[1], [s[0]]), ("correction " + ("same" if k % 16 < 8 else "other"), c[2], [c[1]])] + [("small talk", q, []) for q in r.sample(TALK, 4)] + [("next real message", m["content"], []) for m in late if m["role"] == "user"][:2]
    for kind, q, gold in asks:
        t = time.perf_counter()
        with R.query_vector_memo(), A.recall_session(): hits = [h.chunk_id for h in A._candidates(conn, scope, q, model, 64, tid)]; dense = [(h.chunk_id, h.dense_score) for h in R.retrieve_dense(conn, scope, q, 400, model_name=model)]
        ms = (time.perf_counter() - t) * 1000; w = [stem(x) for x in words(q)]; idf = {x: math.log((N + 1) / (sum(x in y for y in tok.values()) + .5)) for x in w}; tot = sum(idf.values()) or 1; best = max(((sum(idf[x] for x in w if x in tok[i]) / tot, sum(x in tok[i] for x in w), i) for i in hits[:4]), default=(0, 0, None)); sc = [x[1] for x in dense]; top = sc[0] if sc else 0; mid = st.median(sc) if sc else 0; sd = st.pstdev(sc) if len(sc) > 2 else 1
        has = lambda i: i is not None and any(g in rows[i] for g in gold); ROWS.append(dict(chat=k, half="choose" if k % 2 == 0 else "report", size=size, kind=kind, q=q[:120], qchars=len(q), nwords=len(w), cover=round(best[0], 3), hitwords=best[1], best_right=has(best[2]), in4=any(has(i) for i in hits[:4]), dtop=round(top, 3), dgap=round(top - mid, 3), dz=round((top - mid) / (sd or 1), 2), dsecond=round(top - (sc[1] if len(sc) > 1 else 0), 3), dright=has(dense[0][0]) if dense else False, ms=round(ms, 1), chunks=N))
    conn.close()
    if k % 10 == 0: print(k, N, f"{time.time() - T0:.0f}s", flush=True)
os.makedirs("out", exist_ok=True); json.dump(ROWS, open("out/gate.json", "w")); print("DONE", len(ROWS), flush=True); os._exit(0)
