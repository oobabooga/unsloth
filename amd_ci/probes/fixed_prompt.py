"""Tokens the agent's fixed prompt and tools take, by part (no model). usage: fixed_prompt.py BACKEND TOKDIR"""
import json, os, sys, tempfile, copy, asyncio
B, TOK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
home = tempfile.mkdtemp(prefix="claw_", dir=os.environ["CLAW_TMP"]); os.environ["UNSLOTH_STUDIO_HOME"] = home; os.environ["UNSLOTH_STUDIO_PROJECTS_HOME"] = home + "/projects"
os.chdir(B); sys.path.insert(0, B)
import logging; logging.disable(logging.CRITICAL)
import jinja2
from tokenizers import Tokenizer
T = Tokenizer.from_file(TOK + "/tokenizer.json"); env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]); env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
TPL = env.from_string(open(TOK + "/chat_template.jinja", encoding="utf-8").read())
n = lambda s: len(T.encode(s).ids)
render = lambda ms, tools=None: TPL.render(messages=copy.deepcopy(ms), tools=tools or None, add_generation_prompt=True, enable_thinking=False)
from storage import studio_db
from core.claw import prompt, workspace, store, tools as CT, service as S, config as C
from models.inference import ChatCompletionRequest
import routes.inference as R
workspace.ensure_project(); workspace.seed_templates()
svc = S.ClawService(None)
out = {}
for kind in ("chat", "job", "heartbeat"):
    ctx = svc.context(kind); fields = svc.tool_fields(kind, False, context=ctx)
    payload = ChatCompletionRequest.model_validate({"messages": [{"role": "user", "content": "hi"}], "stream": True, **fields, "thread_id": "t"})
    tok = CT.activate(ctx)
    try: sel = asyncio.run(R._select_request_tools(payload, tools_on=True, mcp_allowed=False))
    finally: CT.deactivate(tok)
    out[kind] = (ctx, fields, payload)
    for window in (8192, 32768):
        sysm = svc.system_prompt(kind, ctx.workspace, None, window)
        base = n(render([{"role": "user", "content": "hi"}])); s = n(render([{"role": "system", "content": sysm}, {"role": "user", "content": "hi"}])) - base
        full = n(render([{"role": "system", "content": sysm}, {"role": "user", "content": "hi"}], sel))
        print(kind, "window", window, "| system", s, "| tools", full - s - base, f"({len(sel)})", "| fixed total", full - base, f"= {100*(full-base)//window}% of the window, {100*(full-base)//(window*3//4)}% of the prompt room")
    each = sorted(((n(render([{"role": "user", "content": "hi"}], [t])), t["function"]["name"]) for t in sel), reverse=True)
    blank = n(render([{"role": "user", "content": "hi"}], [{"type": "function", "function": {"name": "x", "description": "", "parameters": {"type": "object", "properties": {}}}}]))
    print("   ", ", ".join(f"{name} {size - blank}" for size, name in each))
for name, text in [("PREAMBLE", prompt.PREAMBLE)] + workspace.persona_sections(True, 8192): print(name, n(text))
