import time
from pathlib import Path
from jinja2 import Environment

env = Environment(extensions=["jinja2.ext.loopcontrols"])
template = env.from_string(Path("assets/chat_templates/gemma-4-edge.jinja").read_text())
for steps in (480, 960, 1920):
    chat = [{"role": "user", "content": "Go."}]
    for k in range(steps):
        call = {"id": f"c{k}", "function": {"name": "f", "arguments": {"x": k}}}
        chat += [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": f"c{k}", "content": "ok"}]
    start = time.perf_counter(); prompt = template.render(messages=chat, bos_token="<bos>")
    print(f"{len(chat)} messages: {time.perf_counter() - start:.2f} s, {len(prompt):,} characters")
