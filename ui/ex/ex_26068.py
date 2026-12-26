import time
from core.inference.turn_record import TurnRecord

chat = [{"role": "user", "content": "Which shelf holds the ledger of the Heron?"}]
record = TurnRecord(lambda: chat)
for k in range(64):  # a command that prints 200 lines, again and again
    text = "\n".join(f"Shelf {k}.{n} keeps box {n * k} of the {('Heron', 'Swift', 'Raven')[n % 3]}" for n in range(200))
    call = {"id": f"c{k}", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "cat %d"}' % k}}
    chat += [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": f"c{k}", "name": "terminal", "content": text}]
    if k < 60: continue
    kept, start = [chat[0], *chat[-2:]], time.perf_counter()  # a compaction: only the last result stays, the rest becomes notes
    record.open(chat, None).attach(kept, list(kept), 500, room=1500, count_tokens=lambda m: len(str(m)) // 4, searchable=False)
    print(f"notes about {k} removed results: {1000 * (time.perf_counter() - start):.0f} ms")
