"""reads the per token file of "klong cmp": (KLD, same top token, loss, reference loss) for the prompt positions and the one-token calls"""
import array, struct


def stat(p):
    d = open(p, "rb").read(); _, a, b, _ = struct.unpack("4i", d[:16]); x = array.array("f"); x.frombytes(d[16:]); return {"prompt": [x[4 * i:4 * i + 4] for i in range(a)], "decode": [x[4 * i:4 * i + 4] for i in range(a, a + b)]}
