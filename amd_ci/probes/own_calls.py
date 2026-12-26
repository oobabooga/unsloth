"""Experiment only: a template that lists the tools but never prints the model's own calls gets them put into the reply they stood in."""
FRONT = '''{%- if messages and tools %}{% set seen = namespace(all=[]) %}{% for m in messages %}{% if m.tool_calls %}{% set put = namespace(text=m.content if m.content is string else "") %}{% for c in m.tool_calls %}{% set put.text = put.text + CALL %}{% endfor %}{% set seen.all = seen.all + [{"role": m.role, "content": put.text}] %}{% else %}{% set seen.all = seen.all + [m] %}{% endif %}{% endfor %}{% set messages = seen.all %}{% endif %}{{ "" }}'''
ARGS = '(c.function.arguments if c.function.arguments is string else c.function.arguments | tojson)'
TAGGED = "'\\n<tool_call>\\n{\"name\": \"' + c.function.name + '\", \"arguments\": ' + " + ARGS + " + '}\\n</tool_call>'"
LISTED = '("" if loop.first else ", ") + c.function.name + "(" %}{% for k, v in c.function.arguments.items() %}{% set put.text = put.text + ("" if loop.first else ", ") + k + "=" + (v | tojson) %}{% endfor %}{% set put.text = put.text + ")"'


def own_calls(template, vocabulary=""):
    if "tool_calls" in template: return template
    if "<tool_call>" in template: return FRONT.replace("CALL", TAGGED) + template
    if "List of tools: [" in template: return FRONT.replace("{% for c in", '{% set put.text = put.text + "<|tool_call_start|>[" %}{% for c in').replace("CALL %}{% endfor %}", LISTED + ' %}{% endfor %}{% set put.text = put.text + "]<|tool_call_end|>" %}') + template
    return template
