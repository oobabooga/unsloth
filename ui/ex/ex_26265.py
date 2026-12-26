from core.inference.tools import _search_conversation
from core.rag import conversation_archive
from storage import studio_db

said = ["My budget for the kitchen is 4,200 euros.", "Noted.", "How do I clean a brass tap?", "With lemon and salt."]
chat = [{"role": ("user", "assistant")[n % 2], "content": text} for n, text in enumerate(said)]
studio_db.upsert_chat_thread({"id": "t", "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
for n, m in enumerate(chat):
    studio_db.upsert_chat_message({"id": f"m{n}", "threadId": "t", "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": n + 2})
conversation_archive.archive_turns("t", chat)
asked = "What is my budget for the kitchen?"
for call in ({"query": asked, "cursor": "None"}, {"query": "budget", "role": "any"}, {"query": "budget", "turn": -1}):
    print(call, "->", _search_conversation(call, {"thread_id": "t", "branch_messages": [*chat, {"role": "user", "content": asked}]}))
