"""Pure signal helpers. No models, no files: everything here is unit-tested."""
import numpy as np
from scipy.ndimage import median_filter

SR = 44100
HOP = SR // 100                    # 10 ms


def frame_rms(x, hop=HOP):
    """RMS of consecutive `hop`-sample frames of a mono signal"""
    k = len(x) // hop
    return np.sqrt((np.asarray(x[:k * hop], np.float64).reshape(k, hop) ** 2).mean(1)) if k else np.zeros(0)


def quietest(rms, lo, hi, width=10):
    """index of the quietest `width`-frame stretch of rms[lo:hi]"""
    lo, hi = max(0, int(lo)), min(len(rms), int(hi))
    if hi <= lo:
        return max(0, min(lo, len(rms) - 1))
    return lo + int(np.argmin(np.convolve(rms, np.ones(width) / width, 'same')[lo:hi]))


def quiet_cuts(x, sr=SR, target_s=30.0, search_s=5.0):
    """Sample positions [0, ..., len(x)] that split x about every `target_s`, each at the quietest point within
    +-`search_s`, so no chunk boundary lands in the middle of a sung note."""
    hop = sr // 100
    rms = frame_rms(x, hop)
    cuts = [0]
    while cuts[-1] / sr + target_s + search_s + 3 < len(x) / sr:
        c = cuts[-1] / sr + target_s
        cuts.append(quietest(rms, (c - search_s) * 100, (c + search_s) * 100) * hop)
    return cuts + [len(x)]


def crossfade_assemble(chunks, cuts, pad):
    """Join converted chunks. Chunk i covers cuts[i]-pad .. cuts[i+1]+pad (clamped to the song); neighbours overlap
    by 2*pad and are joined with sin^2/cos^2 ramps, which sum to exactly 1."""
    n = cuts[-1]
    out = np.zeros(n, np.float32)
    for i, x in enumerate(chunks):
        a, b = max(0, cuts[i] - pad), min(n, cuts[i + 1] + pad)
        x = np.asarray(x, np.float32)
        x = np.pad(x, (0, max(0, (b - a) - len(x))))[:b - a].copy()      # models return a few samples more or less
        f = min(2 * pad, len(x))
        ramp = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
        if i > 0:
            x[:f] *= ramp
        if i < len(chunks) - 1:
            x[-f:] *= ramp[::-1]
        out[a:b] += x
    return out


def fit_gains(target, parts):
    """Least-squares gains that rebuild `target` from `parts`. Separation models change levels; this undoes it.
    Returns (gains, residual in dB relative to the target)."""
    n = min(len(target), *(len(p) for p in parts))
    A = np.stack([np.asarray(p[:n], np.float64).ravel() for p in parts], 1)
    y = np.asarray(target[:n], np.float64).ravel()
    g = np.linalg.lstsq(A, y, rcond=None)[0]
    err = y - A @ g
    return g, float(10 * np.log10((err ** 2).mean() / ((y ** 2).mean() + 1e-20) + 1e-20))


def level_match(x, ref, floor_db=-40.0):
    """gain that gives mono x the RMS of mono ref, measured only where ref is singing"""
    n = min(len(x), len(ref))
    act = np.abs(ref[:n]) > 10 ** (floor_db / 20)
    if not act.any():
        return 1.0
    return float(np.sqrt((ref[:n][act] ** 2).mean() / ((x[:n][act] ** 2).mean() + 1e-20)))


def singer_mask(times, labels, keep_label, lead_mono, win_s=1.6, smooth_s=4.0, sr=SR):
    """Per-sample 0..1 mask, 1 where singer `keep_label` is singing. `times`/`labels` are overlapping windows of
    length `win_s`. Votes are smoothed over `smooth_s`, and each change is moved to the quietest nearby moment."""
    n, step = len(lead_mono), 0.1
    k = int(n / sr / step) + 1
    num, den = np.zeros(k), np.zeros(k)
    for t, l in zip(times, labels):
        a, b = int(t / step), int((t + win_s) / step)
        num[a:b] += (l == keep_label)
        den[a:b] += 1
    seen = np.flatnonzero(den)
    if not len(seen):
        return np.ones(n, np.float32), [(0.0, n / sr, True)]
    frac = num / np.maximum(den, 1)
    idx = np.clip(np.searchsorted(seen, np.arange(k), side='right') - 1, 0, len(seen) - 1)
    m = median_filter((frac[seen[idx]] > 0.5).astype(float), size=int(smooth_s / step) | 1, mode='nearest') > 0.5
    rms = frame_rms(lead_mono, sr // 100)
    edges = np.flatnonzero(np.diff(m.astype(int)))
    pts = [0] + [quietest(rms, ((e + 1) * step - 1) * 100, ((e + 1) * step + 1) * 100, 8) * (sr // 100) for e in edges] + [n]
    vals = [bool(m[0])] + [bool(m[e + 1]) for e in edges]
    mask, segs = np.zeros(n, np.float64), []
    for a, b, v in zip(pts, pts[1:], vals):
        mask[a:b] = v
        segs.append((round(a / sr, 1), round(b / sr, 1), v))
    w = int(0.08 * sr) * 2 + 1                                             # 80 ms cross-fade at each hand-over
    c = np.cumsum(np.pad(mask, (w // 2 + 1, w // 2), mode='edge'))
    return ((c[w:] - c[:-w]) / w)[:n].astype(np.float32), segs


def pitch_report(f0_src, f0_out):
    """how closely the converted voice follows the original melody (both arrays in Hz, NaN = unvoiced)"""
    n = min(len(f0_src), len(f0_out))
    a, b = np.asarray(f0_src[:n]), np.asarray(f0_out[:n])
    ok = ~np.isnan(a) & ~np.isnan(b)
    if not ok.any():
        return dict(voiced_frames=0, median_cents=None, within_50_cents=None)
    c = 1200 * np.log2(b[ok] / a[ok])
    return dict(voiced_frames=int(ok.sum()), median_cents=round(float(np.median(c)), 1), within_50_cents=round(float((np.abs(c) < 50).mean()), 3))
