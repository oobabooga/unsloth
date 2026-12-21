"""Compare the original projection and two alternative replays on the same decoder."""

from pathlib import Path

path = Path(__file__).with_name("replay.py")
text = path.read_text(encoding="utf-8")
marker = "                rows.append(row)"
assert text.count(marker) == 1
text = text.replace(
    marker,
    r"""
                if row["projected"]:
                    row["variants"] = {}
                    for mode in ("hint", "line"):
                        trial = list(fitted)
                        if mode == "hint":
                            trial[0] = dict(trial[0],content=trial[0]["content"] + "\nThe reply was interrupted. Continue exactly where it ends, including any unfinished word or code.")
                        else:
                            prefix, tail = trial[-1]["content"].split("\n[… omitted …]\n")
                            trial[-1] = dict(trial[-1], content=prefix.rsplit("\n",1)[0] + "\n" + tail.split("\n",1)[-1])
                        status2, delta, usage2 = send("/v1/chat/completions", dict(req,messages=trial))
                        assert status2 == 200
                        row["variants"][mode] = dict(delta=delta,usage=usage2)
                rows.append(row)""",
)
exec(compile(text, str(path), "exec"))
