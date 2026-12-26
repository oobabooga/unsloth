import time
from routes import inference

names = {"terminal", "web_search"}
for what, text in (("repeated tag", "[TOOL_CALLS][" * 1200), ("a-a-a-...", "x[ARGS] " + "a-" * 8000)):
    start = time.perf_counter()
    inference._strip_tool_xml_for_display(text, auto_heal_tool_calls=True, enabled_tool_names=names)
    print(what, len(text), "characters, one check:", round(time.perf_counter() - start, 2), "s")
