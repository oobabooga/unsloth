#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""dr.py: prompts and rule of the drafts check. Every second prompt is long (33,000 characters, over 8,000 tokens for Gemma-4), the others have about 800 tokens; 200 written tokens each, greedy.
Per prompt: tokens per step = written / (written - accepted drafts). LIMIT, written down before the first run: the (geometric) mean of new / old over the prompts must be at least 0.99.
On its 95 percent range: PASS = lower end at least 0.99, FAIL = upper end below 0.99, else OPEN: then prompts 64 to 127 follow, once. Counts do not depend on the speed of the PC."""
import math, statistics as st
TASK = ["Summarize this text in three short paragraphs.", "Explain the main idea of this text to a child.", "Write a dialogue between two people who discuss this text.", "List the ten most important facts of this text, one per line.", "Write a Python class that stores the facts of this text, with comments.", "Continue this text in the same style.", "Write a critical review of this text.", "Translate the first half of this text into German."]


def prompt(TX, i):
    k = i // 2; t = TX[k % 4]["d16k"]; a, n = ((k // 4) * 2400, 33000) if i % 2 == 0 else ((k // 4) * 4300, 3600)
    return "Text %d.\n\n" % i + t[a:a + n] + "\n\n" + TASK[(k + k // 8) % 8]


def judge(x, p, name):
    """rows: [prompt tokens, written, accepted, proposed, ms, [tokens]]"""
    s = lambda z: z[1] / max(1, z[1] - z[2]); T = lambda k, a: sum(z[k] for z in a); O = []; V = ""  # noqa: E731
    for w, I in (("all", range(len(x))), ("long", [i for i in range(len(x)) if x[i][0] >= 4000]), ("short", [i for i in range(len(x)) if x[i][0] < 4000])):
        if len(I) < 2: continue
        a, b = [x[i] for i in I], [p[i] for i in I]; q = [math.log(s(v) / s(u)) for u, v in zip(a, b)]; g = st.mean(q); h = (1.98 if len(q) > 100 else 2.0 if len(q) > 50 else 2.04) * st.stdev(q) / math.sqrt(len(q)); g, lo, hi = math.exp(g), math.exp(g - h), math.exp(g + h); v = "PASS" if lo >= 0.99 else "FAIL" if hi < 0.99 else "OPEN"; V = V or v
        O.append("DRAFTS %s, %s %d prompts (%d to %d tokens): tokens per step new / old %+.2f%% (95 percent range %+.2f to %+.2f) %s | accepted / proposed old %d / %d (%.1f%%), new %d / %d (%.1f%%) | texts equal %d of %d" % (name, w, len(q), min(z[0] for z in a), max(z[0] for z in a), 100 * (g - 1), 100 * (lo - 1), 100 * (hi - 1), v if w == "all" else "(information)", T(2, a), T(3, a), 100 * T(2, a) / max(1, T(3, a)), T(2, b), T(3, b), 100 * T(2, b) / max(1, T(3, b)), sum(u[5] == v[5] for u, v in zip(a, b)), len(q)))
    return V, O
