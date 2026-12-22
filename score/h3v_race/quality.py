#!/usr/bin/env python3
"""H3 video gfx1151 race quality gate (#20223 rule, as scripts/h3_exact_regate/gate.py).
REF = fp32 attention (base + H3V_FP32_ATTN=1), OFF = base Auto, K = base with the flash_attn kernel forced
(UNSLOTH_DIFFUSION_ROCM_FLASH=1; the same-card bf16 kernel-swap floor), X = head Auto (INT8 race), KILL = head with
UNSLOTH_H3_VIDEO_GFX1151_RACE=0. Per row i, metric M = distance to REF:
  d_i(X) = M(X_i, REF_i) - M(OFF_i, REF_i);  floor_M = mean_i |M(K_i, REF_i) - M(OFF_i, REF_i)|
X passes iff CI95 upper(mean d(X)) <= floor_M for every metric (LPIPS mean / worst frame over 16 evenly spaced
frames, audio log-mel L1, MCD, -SNR). Paired bootstrap 20000, seed 0.
usage: quality.py OUT_JSON RUN_DIR [RUN_DIR ...]   (RUN_DIR = an extracted artifact root holding dbench/states)"""
import glob, io, json, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h3v_i8default" / "vid"))
from audio_score import logmel  # noqa: E402

ARMS = {"OFF": ("base", "q_off"), "K": ("base", "q_k"), "REF": ("base", "q_ref"), "X": ("head", "q_x"),
        "KILL": ("head", "q_kill")}


def frames(path):
    import av
    with av.open(str(path)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])])


def audio(path):
    import av
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None, 0
        st = c.streams.audio[0]
        sr = st.rate
        chunks = [f.to_ndarray() for f in c.decode(st)]
    x = np.concatenate(chunks, axis=-1).astype(np.float64)  # planar [channels, samples] or packed [1, samples*ch]
    return x, sr


def mcd(ma, mb, n=13):
    from scipy.fft import dct
    ca, cb = dct(ma, type=2, norm="ortho", axis=-1)[..., 1:n], dct(mb, type=2, norm="ortho", axis=-1)[..., 1:n]
    return float(np.mean((10 / np.log(10)) * np.sqrt(2 * ((ca - cb) ** 2).sum(-1))))


def renders(cell_dir):
    """{row id: studio mp4 path}: each render's dbench mp4 matched to Studio's own MP4 by its middle frame."""
    rec = json.loads((cell_dir / "record.json").read_text())
    studio = {p: frames(p) for p in sorted(cell_dir.glob("studio_*.mp4"))}
    out = {}
    if not studio:
        return out, rec
    for r in rec.get("renders", []):
        mine = frames(cell_dir / r["mp4"])
        mid = len(mine) // 2
        err = {p: float(np.abs(studio[p][min(mid, len(studio[p]) - 1)].astype(np.int16) - mine[mid]).mean()) for p in studio}
        best = min(err, key=err.get)
        assert err[best] < 4.0 and sorted(err.values())[1:2] != [err[best]], (cell_dir, r["id"], err)
        out[r["id"]] = best
    return out, rec


def main():
    out_json, dirs = sys.argv[1], [Path(d) for d in sys.argv[2:]]
    import lpips, torch
    net = lpips.LPIPS(net="alex", verbose=False).eval()
    t = lambda x: torch.from_numpy(x.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]  # noqa: E731
    rows, info, media = {}, {}, {}
    for d in dirs:  # rows are unique per prompt + seed; an arm's renders may come from several jobs
        st = next(Path(d).glob("**/dbench/states"))
        for cd in sorted(st.glob("*/runs/h3v_race__q_*")):
            tag = cd.name.replace("h3v_race__", "")
            new, state = d.name[:1] in "nm", cd.parents[1].name
            if tag.startswith("q_x4") or tag == "q_kill" or (new and state != "head"):
                continue
            arm = ("X" if new else "X32") if tag == "q_x" else next((a for a, (_, t) in ARMS.items() if t == tag), None)
            if arm is None or not (cd / "record.json").exists():
                continue
            m, rec = renders(cd)
            if not m:
                continue
            media.setdefault(arm, {}).update(m)
            info.setdefault(arm, []).append({"dir": str(cd), "attention": (rec.get("status_after") or {}).get("attention_backend"),
                                             "walls": [r.get("wall_s") for r in rec.get("renders", [])]})
    for row in sorted(media.get("REF", {})):
        fr = frames(media["REF"][row]); ar, sr = audio(media["REF"][row])
        idx = np.linspace(0, len(fr) - 1, 16).round().astype(int)
        for arm in media:
            if arm == "REF" or row not in media[arm]:
                continue
            fx = frames(media[arm][row]); ax, srx = audio(media[arm][row])
            with torch.no_grad():
                lp = [float(net(t(fx[i]), t(fr[i]))) for i in idx]
            r = {"lpips_mean": float(np.mean(lp)), "lpips_max": float(np.max(lp)),
                 "frames_identical": bool(np.array_equal(fx, fr))}
            if ar is not None and ax is not None:
                n = min(ar.shape[-1], ax.shape[-1]); a, b = ax[..., :n], ar[..., :n]
                err = float(((a - b) ** 2).sum()); ma, mb = logmel(a, sr), logmel(b, sr)
                r.update(logmel_l1=float(np.abs(ma - mb).mean()), mcd_db=mcd(ma, mb),
                         neg_snr_db=-(99.0 if err == 0 else float(10 * np.log10((b ** 2).sum() / err))))
            rows.setdefault(arm, {})[row] = r
            print(arm, row, json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    # distances to OFF (bf16, native attention), pictures and sound: is X further from bf16 than another bf16 kernel is?
    to_off = {}
    for arm in ("X", "X32", "K"):
        for row in sorted(set(media.get(arm, {})) & set(media.get("OFF", {}))):
            fx, fo = frames(media[arm][row]), frames(media["OFF"][row])
            idx = np.linspace(0, len(fo) - 1, 16).round().astype(int)
            with torch.no_grad():
                lp = [float(net(t(fx[i]), t(fo[i]))) for i in idx]
            (ax, sr), (ao, _) = audio(media[arm][row]), audio(media["OFF"][row])
            n = min(ao.shape[-1], ax.shape[-1]); a, b = ax[..., :n], ao[..., :n]; ma, mb = logmel(a, sr), logmel(b, sr)
            err = float(((a - b) ** 2).sum())
            to_off.setdefault(arm, {})[row] = {"lpips_mean": float(np.mean(lp)), "lpips_max": float(np.max(lp)), "logmel_l1": float(np.abs(ma - mb).mean()), "mcd_db": mcd(ma, mb),
                "neg_snr_db": -(99.0 if err == 0 else float(10 * np.log10((b ** 2).sum() / err))), "rms_db": float(10 * np.log10((a ** 2).mean() / (b ** 2).mean()))}
    direct = {a: {k: v["lpips_mean"] for k, v in m.items()} for a, m in to_off.items()}
    def pair(p, q, m):
        rr = sorted(set(p) & set(q))
        x = np.array([p[i][m] - q[i][m] for i in rr]); g = np.random.default_rng(0); bs = x[g.integers(0, len(x), (20000, len(x)))].mean(1)
        return {"n": len(rr), "a": float(np.mean([p[i][m] for i in rr])), "b": float(np.mean([q[i][m] for i in rr])), "d": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    M5 = ["lpips_mean", "lpips_max", "logmel_l1", "mcd_db", "neg_snr_db"]
    pairs = {f"to OFF: {p} - {q}": {m: pair(to_off[p], to_off[q], m) for m in M5} for p, q in (("X", "K"), ("X32", "K"), ("X", "X32"))}
    pairs.update({f"to REF: {p} - {q}": {m: pair(rows[p], rows[q], m) for m in M5} for p, q in (("X", "OFF"), ("X", "K"), ("X", "X32"), ("X32", "OFF"))})
    loud = {a: [round(v["rms_db"], 2) for v in to_off[a].values()] for a in to_off}
    print("PAIRS", json.dumps(pairs, indent = 1), "LOUD", json.dumps(loud), flush = True)
    # pairwise identity: KILL vs OFF, K vs OFF, X vs OFF frames
    mets = ["lpips_mean", "lpips_max", "logmel_l1", "mcd_db", "neg_snr_db"]
    off, k = rows.get("OFF", {}), rows.get("K", {})
    rk = sorted(set(off) & set(k))
    floor = {m: float(np.mean([abs(k[i][m] - off[i][m]) for i in rk])) if rk and all(m in k[i] for i in rk) else None for m in mets}
    res = {"rule": __doc__.split("usage")[0].strip(), "direct_lpips_vs_off": direct, "to_off": to_off, "pairs": pairs, "loud": loud, "floor": floor, "n_floor_rows": len(rk), "arms": {}, "info": info, "rows": rows}
    rng = np.random.default_rng(0)
    for arm in ("X", "X32", "K"):
        x = rows.get(arm, {}); rr = sorted(set(x) & set(off))
        if not rr:
            continue
        a = {"n": len(rr), "metrics": {}, "pass": True}
        for m in mets:
            if not all(m in x[i] and m in off[i] for i in rr):
                a["metrics"][m] = None; a["pass"] = False; continue
            d = np.array([x[i][m] - off[i][m] for i in rr])
            bs = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
            up = float(np.percentile(bs, 97.5))
            ok = floor[m] is not None and up <= floor[m]
            a["metrics"][m] = {"arm_vs_ref": float(np.mean([x[i][m] for i in rr])), "off_vs_ref": float(np.mean([off[i][m] for i in rr])),
                               "d_mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), up], "floor": floor[m], "pass": ok}
            a["pass"] &= ok
        res["arms"][arm] = a
    Path(out_json).write_text(json.dumps(res, indent=1))
    print(json.dumps({"floor": floor, "arms": {k: {"n": v["n"], "pass": v["pass"], **{m: (v["metrics"][m] or {}).get("ci95") for m in mets}} for k, v in res["arms"].items()}}, indent=1))


if __name__ == "__main__":
    main()
