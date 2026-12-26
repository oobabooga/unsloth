"""What the page puts before a tool chat: this checkout's own tips for these tools and this window, and the date. The date is one fixed day, so both sides read the same."""
from types import SimpleNamespace


def opening(tools, repo, window, today="2026-12-25", drop_address=False):
    """-> (tools as this checkout describes them for the window, [system message])"""
    from routes import inference as R
    try:
        from core.inference.brief_tools import fit_tool_descriptions
        tools = fit_tool_descriptions(tools, window)
    except ImportError: pass  # older checkouts have one text for every window
    tips = R._build_tool_action_nudge(tools=tools, model_name=repo)
    tips = R._apply_compaction_nudge(tips, tools, checkpoint_fitted=True, payload=SimpleNamespace(context_policy="checkpoint"))
    if drop_address:  # one arm: main without its sentence about addresses
        tip = R._TOOL_ADDRESS_TIP; assert tip in tips; tips = tips.replace(" " + tip, "").replace(tip + " ", "").replace(tip, "")
    line = R.current_date_prompt_line; R.current_date_prompt_line = lambda *x, **k: f"{R.CURRENT_DATE_PROMPT_PREFIX}{today}." if line(*x, **k) else ""
    try: date = R._apply_current_date_prompt("", None, include_api_key=True, template_default=False, tools=True, controls=())
    finally: R.current_date_prompt_line = line
    assert "Tools are available" in tips or "read it with web_search" in tips or "older turns are removed" in tips, "no tips from this checkout"
    return tools, [{"role": "system", "content": "\n\n".join(x for x in (date, tips) if x)}]


def check(first, system, shown):
    """Stops the whole job when the first request of a chat goes out without the tips. They may stand in another message where a template has no system role."""
    import os
    tips = system.split("\n\n", 1)[-1][:80]; sent = [str(m.get("content")) for m in first]
    if not any(tips in x for x in sent): print("\nFATAL: the first request has no tips:", repr(sent[:1])[:400], flush=True); os._exit(7)
    if not shown: print("\nFLAGS FIRST SYSTEM TEXT", first[0].get("role"), repr(sent[0]), flush=True); shown.append(1)
