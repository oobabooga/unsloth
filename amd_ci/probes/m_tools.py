"""m_tools.py BACKEND: per window, tools the agent offers, tokens as Studio really sends them, prompt, room left"""
import json,os,sys,tempfile,asyncio
B=os.path.abspath(sys.argv[1]); home=tempfile.mkdtemp(prefix="mt_",dir=os.environ["CLAW_TMP"]); os.environ["UNSLOTH_STUDIO_HOME"]=home; os.environ["UNSLOTH_STUDIO_PROJECTS_HOME"]=home+"/projects"
W=os.environ["WORKSPACE"]; os.chdir(B); sys.path.insert(0,B)
import logging; logging.disable(50)
from tokenizers import Tokenizer; T=Tokenizer.from_file(next(p for p in (W+"/tok/tokenizer.json",W+"/temp/census-tokenizer/tokenizer.json") if os.path.exists(p))); n=lambda s: len(T.encode(s).ids)
from core.claw import fit,service as S,workspace,tools as CT
from core.inference.brief_tools import fit_tool_descriptions
from models.inference import ChatCompletionRequest
import routes.inference as R
workspace.ensure_project(); workspace.seed_templates(); svc=S.ClawService(None)
for kind in ("chat","job","heartbeat"):
    for w in (4096,6144,8192,12288,16384,24576,32768):
        ctx=svc.context(kind); s=svc.system_prompt(kind,ctx,None,w); f=svc.tool_fields(kind,False,context=ctx); tok=CT.activate(ctx)
        try: sel=asyncio.run(R._select_request_tools(ChatCompletionRequest.model_validate({"messages":[{"role":"user","content":"hi"}],"stream":True,**f,"thread_id":"t"}),tools_on=True,mcp_allowed=False))
        finally: CT.deactivate(tok)
        z=fit_tool_descriptions(sel,w); full=n("\n".join(map(json.dumps,sel))); sent=n("\n".join(map(json.dumps,z)))
        print(f"{kind:9} {w:6} system {n(s):5} tools {len(sel):2} full {full:5} sent {sent:5} agent's guess {ctx.tool_tokens:5} room {fit.room(w):6} left {fit.room(w)-n(s)-sent:6} without {ctx.missing} {sorted(ctx.left_out)}",flush=True)
