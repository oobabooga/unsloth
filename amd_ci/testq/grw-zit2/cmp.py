import sys, torch; a, b = (torch.load(x) for x in sys.argv[2:4])
for r in a:
    x, y = a[r], b[r]; eq = x[0] == y[0]
    print("CMP", sys.argv[1], "run", r, "rows equal", int(eq.all(1).sum()), "of", len(eq), "| first token equal", bool((x[1][0].argmax(-1) == y[1][0].argmax(-1)).all()), "| logits of the first token differ by", round(float((x[1][0] - y[1][0]).abs().max()), 5), "of", round(float(x[1][0].abs().max()), 2))
