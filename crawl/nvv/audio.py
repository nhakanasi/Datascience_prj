"""Signal helpers: decoding, resampling, frame energy, edge tightening, fades and level checks."""
import io
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

FRAME_S = 0.025
HOP_S = 0.010


def decode(wav_bytes):
    x, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def resample(x, sr, target=16000):
    if sr == target:
        return x
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def frame_db(x, sr):
    """RMS level in dBFS per frame; frame i starts at i * HOP_S."""
    win, hop = int(FRAME_S * sr), int(HOP_S * sr)
    x = np.pad(x, (0, max(0, win - len(x))))
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    return 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)


def noise_floor_db(db):
    """Background level of an utterance: the quietest decile of its frames."""
    return float(np.percentile(db, 10))


def power_mean_db(db):
    return float(10 * np.log10(np.mean(10 ** (db / 10))))


def active_region(db, lo_s, hi_s, prior, floor_db, rel_db=6.0, range_db=30.0, merge_gap_s=0.2):
    """Tighten [lo_s, hi_s] to where the sound actually is.

    Frames louder than max(floor + rel_db, local peak - range_db) are active; active runs separated
    by less than merge_gap_s are merged and the run overlapping `prior` (start_s, end_s) most is kept
    (loudest run on ties). Returns (start_s, end_s) or None if nothing is active."""
    i0, i1 = int(lo_s / HOP_S), min(len(db), int(np.ceil(hi_s / HOP_S)))
    seg = db[i0:i1]
    if len(seg) == 0:
        return None
    active = seg > max(floor_db + rel_db, seg.max() - range_db)
    on = np.flatnonzero(active)
    if len(on) == 0:
        return None

    max_gap = int(merge_gap_s / HOP_S)
    splits = np.flatnonzero(np.diff(on) > max_gap + 1)
    runs = [(r[0], r[-1] + 1) for r in np.split(on, splits + 1)]

    def rank(run):
        s, e = (i0 + run[0]) * HOP_S, (i0 + run[1] - 1) * HOP_S + FRAME_S
        overlap = max(0.0, min(e, prior[1]) - max(s, prior[0]))
        return overlap, float(np.sum(10 ** (seg[run[0]:run[1]] / 10)))

    best = max(runs, key=rank)
    return (i0 + best[0]) * HOP_S, (i0 + best[1] - 1) * HOP_S + FRAME_S


def fade(x, sr, fade_s):
    n = min(int(fade_s * sr), len(x) // 2)
    if n:
        ramp = np.linspace(0.0, 1.0, n, dtype=x.dtype)
        x = x.copy()
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def clipped_fraction(x, level=0.999):
    return float(np.mean(np.abs(x) >= level)) if len(x) else 0.0
