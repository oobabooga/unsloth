"""Public benchmark questions as a Studio user would ask them: long text behind addresses, a chat history as earlier turns. Scoring by exact rules, no judge model."""
import json, os, re, string
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
PICK = json.load(open(os.path.join(HERE, "public_questions.json")))
DOC = "https://example.org/document"

def _get(repo, name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type="dataset", revision=PICK["revisions"][repo])

def load(name, part):
    """-> [dict(id, pages {url: text}, history [turns], ask, gold, ...)] in the picked order."""
    ids = PICK[part][name]
    if name == "babilong":
        from babilong_prompts import DEFAULT_PROMPTS
        data = {t: json.load(open(_get("RMT-team/babilong", f"data/{t}/16k.json"))) for t in sorted({i.split("-")[0] for i in ids})}; out = []
        for i in ids:
            t, n = i.split("-"); r = data[t][int(n)]; p = DEFAULT_PROMPTS[t]   # the official instruction, examples and answer format
            out.append(dict(id=i, kind=t, pages={DOC: r["input"]}, history=[], question=r["question"], gold=r["target"],
                            ask=f"{p['instruction']}\n\n{p['examples']}\n\n{p['post_prompt']}\n\nThe context is the text at {DOC}. Read all of it.\n\nQuestion: {r['question'].strip()}"))
        return out
    if name == "longbench":
        rows = {r["_id"]: r for r in json.load(open(_get("THUDM/LongBench-v2", "data.json"), encoding="utf-8"))}
        return [dict(id=i, kind=rows[i]["domain"], pages={DOC: rows[i]["context"]}, history=[], gold=rows[i]["answer"],
                     ask=f"Please read the text at {DOC} (all of it) and answer the question below.\n\nWhat is the correct answer to this question: {rows[i]['question'].strip()}\nChoices:\n(A) {rows[i]['choice_A'].strip()}\n(B) {rows[i]['choice_B'].strip()}\n(C) {rows[i]['choice_C'].strip()}\n(D) {rows[i]['choice_D'].strip()}\n\n"
                         "Format your response as follows: \"The correct answer is (insert answer here)\".") for i in ids]
    if name == "musique":
        rows = {}
        for l in open(_get("dgslibisey/MuSiQue", "musique_ans_v1.0_dev.jsonl"), encoding="utf-8"):
            r = json.loads(l); rows[r["id"]] = r
        out = []
        for i in ids:
            r = rows[i]; ps = sorted(r["paragraphs"], key=lambda p: p["idx"]); n = len(ps)
            out.append(dict(id=i, kind=i[:4], pages={f"https://example.org/pages/{k + 1}": f"# {p['title']}\n\n{p['paragraph_text']}" for k, p in enumerate(ps)}, history=[], gold=r["answer"], also=r["answer_aliases"],
                            ask=f"The answer to the question below needs facts from several of {n} short pages: https://example.org/pages/1, https://example.org/pages/2 and so on up to https://example.org/pages/{n}. Read all {n} pages, then answer.\n\nQuestion: {r['question']}\n\nEnd your reply with one line: Answer: and the short answer."))
        return out
    if name == "gsm8k":
        import pandas as pd
        t = pd.read_parquet(_get("openai/gsm8k", "main/test-00000-of-00001.parquet"))
        return [dict(id=i, kind="math", pages={}, history=[], gold=t.answer[int(i)].split("####")[-1].strip(), ask=f"{t.question[int(i)]}\n\nWork it out step by step. End your reply with one line: #### and the number.") for i in ids]
    if name == "longmemeval":
        rows = {d["question_id"]: d for d in json.load(open(_get("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json"), encoding="utf-8"))}; out = []
        for i in ids:
            d = rows[i]; h = []
            for date, ses in sorted(zip(d["haystack_dates"], d["haystack_sessions"]), key=lambda x: x[0]): h += [dict(role=t["role"], content=t["content"]) for t in ses if (t["content"] or "").strip()]
            out.append(dict(id=i, kind=d["question_type"], pages={}, history=h, gold=str(d["answer"]), ask=f"{d['question']}\n\nEnd your reply with one line: Answer: and the short answer."))
        return out
    raise KeyError(name)

# ---- scoring
def plain(text): return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
def norm(s):
    """The usual normal form of extractive question answering: lower case, no punctuation, no articles, single spaces."""
    s = "".join(c for c in s.lower() if c not in set(string.punctuation) | set("‘’“”–")); return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
def last_line(text):
    found = re.findall(r"answer\s*\**\s*:\s*\**\s*(.+)", text, flags=re.I); return found[-1].strip().strip("*").strip() if found else ""
NUM = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(), map(str, range(13))))
def score(name, q, reply):
    """-> dict(ok, said, ...): `ok` is the main score, the rest is told beside it."""
    text = plain(reply)
    if name == "babilong":
        from babilong_metrics import TASK_LABELS, compare_answers
        labels = TASK_LABELS[q["kind"]]; ok = compare_answers(q["gold"], text, q["question"], labels)   # the official rule: first sentence only
        any_ = any(compare_answers(q["gold"], s, q["question"], labels) for s in re.split(r"[.\n]+", text)[-3:])
        return dict(ok=bool(ok), said=text[:200], loose=bool(ok or any_))
    if name == "longbench":
        t = text.replace("*", ""); m = re.search(r"The correct answer is \(([A-D])\)", t) or re.search(r"The correct answer is ([A-D])", t)   # the official rule
        m2 = re.findall(r"\(([A-D])\)|\b([A-D])\b(?=\W*$)", t); said = m[1] if m else ""
        return dict(ok=said == q["gold"], said=said, loose=(said or ("".join(m2[-1]) if m2 else "")) == q["gold"])
    if name == "gsm8k":
        clean = lambda s: s.replace(",", "").replace("$", "").rstrip(".")
        m = re.findall(r"####\s*\**\s*\$?(-?[0-9.,]+)", text); n = re.findall(r"-?\$?\d[\d,]*(?:\.\d+)?", text); said = clean(m[-1]) if m else ""
        same = lambda s: bool(s) and s.replace(".", "", 1).lstrip("-").isdigit() and abs(float(s) - float(clean(q["gold"]))) < 1e-6
        return dict(ok=same(said), said=said, loose=same(said or (clean(n[-1]) if n else "")))
    golds = [q["gold"], *q.get("also", [])]; line = last_line(text); words = lambda s: " ".join(NUM.get(w, w) for w in norm(s).split()) if name == "longmemeval" else norm(s)
    has = lambda s: any(f" {words(g)} " in f" {words(s)} " for g in golds if words(g))
    def f1(g):
        a, b = words(line).split(), words(g).split(); c = sum((Counter(a) & Counter(b)).values()); return 2 * c / (len(a) + len(b)) if a and b else 0.0
    return dict(ok=has(line), said=line[:200], loose=has(text), em=any(words(line) == words(g) for g in golds), f1=round(max(map(f1, golds)), 3))
