"""The definition of a loop, fixed before the first run. No model, no page: text in, verdict out."""
import re
def tail_repeat(text, least=4, chars=400, longest=4000):
    """The text ends in one block written `least` times or more in a row, `chars` characters or more in all. Returns (times, length of the block)."""
    t = text.rstrip(); t = t[-24000:]
    # the last write may be cut in the middle: allow the end to be a part of the block
    for p in range(1, min(longest, len(t) // least) + 1):
        n = 0; i = len(t) - 1
        while i - p >= 0 and t[i] == t[i - p]: i -= 1; n += 1
        if n >= p * (least - 1) and n + p >= chars and re.search(r"\w", t[-p:]): return (n + p) / p, p
    return None
def distinct_share(text, words=600, n=8):
    """Share of different 8-word runs in the last 600 words, digits all read as 0."""
    w = re.sub(r"\d", "0", text.lower()).split()[-words:]
    g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return len(set(g)) / len(g) if len(g) > 200 else 1.0
def loop(text, finish):
    """exact: ends in a block written 4 times or more. near: hit the window AND under 30 % of the last 8-word runs are different."""
    e = tail_repeat(text)
    if e: return "exact"
    if finish == "length" and distinct_share(text) < 0.30: return "near"
    return ""
FOREIGN = re.compile(r"[\u0400-\u052f\u0590-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")
def foreign(answer): return FOREIGN.findall(answer)
