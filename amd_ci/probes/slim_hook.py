"""hook.py SCRIPT args...: run a replay script; every TurnRecord attach / told() call goes to $CAP.pkl (one pickle per call)."""
import os, sys, pickle, runpy, jinja2
real = jinja2.Environment; done = []
def install():
    if done or not os.environ.get("CAP"): return
    done.append(1)
    import core.inference.turn_record as R, core.inference.cut_matches as M
    from core.inference.llama_cpp import LlamaCppBackend as B
    out = open(os.environ["CAP"] + ".pkl", "wb"); last = {}
    def setattr_(self, k, v):
        if k == "count_chat_tokens":
            f = v
            def v(messages, system=None, tools=None, *x, **kw): last.update(messages=messages, tools=tools, kw=kw, x=x, system=system); return f(messages, system, tools, *x, **kw)
        object.__setattr__(self, k, v)
    B.__setattr__ = setattr_
    att, opn, told = R._Draft.attach, R.TurnRecord.open, M.told
    def open_(self, messages, source):
        d = opn(self, messages, source)
        if d: d._cap = dict(branch=list(self._branch()), made=list(self._made.values()))
        return d
    def attach(self, kept, projected, tokens, *, room, most=0, count_tokens, searchable):
        cap = getattr(self, "_cap", None); same = None
        if count_tokens and cap:
            count_tokens(projected); same = last.get("messages") == projected
        rec = dict(kind="attach", **cap, messages=list(self.messages), source=self.source, kept=list(kept), projected=list(projected), tokens=tokens, room=room, most=most, searchable=searchable, tools=last.get("tools"), same=same)
        blob = pickle.dumps(rec)
        got = att(self, kept, projected, tokens, room=room, most=most, count_tokens=count_tokens, searchable=searchable)
        pickle.dump((blob, pickle.dumps(got)), out); out.flush(); return got
    R.TurnRecord.open, R._Draft.attach = open_, attach
    def told_(text, begin, request, chars, page_end=None):
        got = told(text, begin, request, chars, page_end)
        ends = [(n, page_end(n)) for n in range(0, chars + 1, 1 if chars < 1 else 20)] if page_end else None
        pickle.dump((pickle.dumps(dict(kind="told", text=text, begin=begin, request=request, chars=chars, ends=ends)), pickle.dumps(got)), out); out.flush(); return got
    M.told = told_
    import core.inference.tools as T
    if getattr(T, "told", None) is told: T.told = told_
def env(*a, **k): install(); return real(*a, **k)
jinja2.Environment = env
sys.argv = sys.argv[1:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name="__main__")
