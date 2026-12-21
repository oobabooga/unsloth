"""Measure exact re-generation of a partial last line without changing any stored bytes."""

from pathlib import Path

path = Path(__file__).with_name("replay.py")
text = path.read_text(encoding="utf-8")
marker = "                rows.append(row)"
assert text.count(marker) == 1
text = text.replace(
    marker,
    r"""
                if row["projected"] and kind in ("sum", "close"):
                    variants = row["variants"] = {}
                    original = fitted[-1]["content"]
                    for offset in (0,1):
                        prefix, sep, line = original.rpartition("\n")
                        assert sep and line
                        overlap = sep * offset + line
                        trial = [*fitted[:-1],dict(fitted[-1],content=original[:-len(overlap)])]
                        status2, delta, usage2 = send("/v1/chat/completions", dict(req,messages=trial))
                        assert status2 == 200
                        variants[str(offset)] = dict(prefix=overlap,delta=delta,usage=usage2)
                rows.append(row)""",
)
exec(compile(text, str(path), "exec"))
