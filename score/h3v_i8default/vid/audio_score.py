#!/usr/bin/env python3
"""h3d17 audio error of every arm's soundtrack against the reference arm's, same prompt + seed (VSCV_SAVE_AUDIO=1
renders write <arm>/<row>_audio.npz). Waveform SNR (dB, higher = closer) and log-mel L1 (80 mel bands, natural log of
power + 1e-5; lower = closer). Usage: audio_score.py OUT REF_ARM ARM [ARM ...]; prints AUDIO_SCORE lines, appends
OUT/audio_scores.json."""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np


def mel_fb(sr: int, n_fft: int, n_mels: int = 80) -> np.ndarray:
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        a, b, c = bins[i - 1], bins[i], bins[i + 1]
        for j in range(a, b):
            fb[i - 1, j] = (j - a) / max(1, b - a)
        for j in range(b, c):
            fb[i - 1, j] = (c - j) / max(1, c - b)
    return fb


def logmel(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    x = x.reshape(-1, x.shape[-1]) if x.ndim > 1 else x[None]
    win = np.hanning(n_fft)
    fb = mel_fb(sr or 44100, n_fft)
    out = []
    for ch in x:
        n = 1 + max(0, (len(ch) - n_fft) // hop)
        fr = np.stack([ch[i * hop:i * hop + n_fft] * win for i in range(n)])
        p = np.abs(np.fft.rfft(fr, axis = 1)) ** 2
        out.append(np.log(p @ fb.T + 1e-5))
    return np.stack(out)


def main() -> int:
    out, ref_arm, arms = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    res = []
    for arm in arms:
        for p in sorted(glob.glob(str(out / arm / "*_audio.npz"))):
            rp = out / ref_arm / Path(p).name
            if not rp.exists():
                continue
            A, B = np.load(p), np.load(rp)
            a, b = A["audio"].astype(np.float64), B["audio"].astype(np.float64)
            sr = int(B["sr"]) if "sr" in B else 0
            a = np.squeeze(a)
            b = np.squeeze(b)
            if a.shape != b.shape:
                n = min(a.shape[-1], b.shape[-1])
                a, b = a[..., :n], b[..., :n]
            # time is the longest axis; put it last
            if a.ndim == 2 and a.shape[0] > a.shape[1]:
                a, b = a.T, b.T
            err = float(((a - b) ** 2).sum())
            snr = 99.0 if err == 0 else float(10 * np.log10((b ** 2).sum() / err))
            ma, mb = logmel(a, sr), logmel(b, sr)
            r = {"arm": arm, "ref": ref_arm, "row": Path(p).stem.replace("_audio", ""), "shape": list(a.shape), "sr": sr,
                 "snr_db": round(snr, 2), "logmel_l1": round(float(np.abs(ma - mb).mean()), 4),
                 "identical": bool(np.array_equal(a, b))}
            res.append(r)
            print("AUDIO_SCORE", json.dumps(r), flush = True)
    f = out / "audio_scores.json"
    old = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps(old + res, indent = 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
