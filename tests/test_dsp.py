import numpy as np
import pytest
from singvoice import dsp

SR = dsp.SR


def tone(sec, hz=220.0, amp=0.3):
    return amp * np.sin(2 * np.pi * hz * np.arange(int(sec * SR)) / SR)


def test_cuts_land_in_the_silences():
    x = tone(100)
    for g in (28.0, 61.0):                                     # two half-second rests
        x[int(g * SR):int((g + 0.5) * SR)] = 0
    cuts = dsp.quiet_cuts(x)
    assert cuts[0] == 0 and cuts[-1] == len(x)
    assert 28.0 <= cuts[1] / SR <= 28.5 and 61.0 <= cuts[2] / SR <= 61.5
    assert dsp.quiet_cuts(tone(20)) == [0, 20 * SR]            # a short song is one chunk


@pytest.mark.parametrize('wobble', [-40, 0, 40])
def test_chunks_reassemble_to_the_original(wobble):
    """cut, 'convert' (identity, with a few samples more or less, as real models return) and join"""
    x = tone(90).astype(np.float32)
    cuts, pad = dsp.quiet_cuts(x), SR // 4
    parts = []
    for a, b in zip(cuts, cuts[1:]):
        c = x[max(0, a - pad):min(len(x), b + pad)]
        parts.append(c[:wobble] if wobble < 0 else np.pad(c, (0, wobble)))
    y = dsp.crossfade_assemble(parts, cuts, pad)
    assert len(y) == len(x) and np.abs(y[:-100] - x[:-100]).max() < 1e-5


def test_gains_are_recovered():
    r = np.random.default_rng(0)
    a, b = r.standard_normal((2, SR, 2))
    g, residual = dsp.fit_gains(0.8 * a + 1.1 * b, [a, b])
    assert np.allclose(g, [0.8, 1.1], atol=1e-6) and residual < -100


def test_level_match_ignores_silence():
    ref = np.concatenate([tone(1, amp=0.4), np.zeros(5 * SR)])
    x = np.concatenate([tone(1, amp=0.1), np.zeros(5 * SR)])
    assert abs(dsp.level_match(x, ref) - 4.0) < 0.05
    assert dsp.level_match(x, np.zeros(len(x))) == 1.0


def test_duet_mask_follows_the_singer_and_switches_in_the_gap():
    lead = tone(40)
    lead[int(19.6 * SR):int(20.4 * SR)] = 0                    # breath between the two singers
    t = np.arange(0, 38, 0.4)
    mask, segs = dsp.singer_mask(t, (t > 19.4).astype(int), 0, lead)
    assert len(mask) == len(lead) and [s[2] for s in segs] == [True, False]
    assert 19.5 <= segs[0][1] <= 20.5
    assert mask[5 * SR] == 1 and mask[35 * SR] == 0 and np.abs(np.diff(mask)).max() < 0.001
    flip, _ = dsp.singer_mask(t, (t > 19.4).astype(int), 1, lead)
    assert np.allclose(mask + flip, 1, atol=1e-5)


def test_one_mislabelled_window_does_not_flip_the_singer():
    lab = np.zeros(95, int)
    lab[40] = 1
    _, segs = dsp.singer_mask(np.arange(95) * 0.4, lab, 0, tone(40))
    assert len(segs) == 1 and segs[0][2]


def test_pitch_report():
    f = np.full(100, 220.0)
    f[:10] = np.nan
    assert dsp.pitch_report(f, f * 2 ** (10 / 1200)) == dict(voiced_frames=90, median_cents=10.0, within_50_cents=1.0)
    assert dsp.pitch_report(f * np.nan, f)['voiced_frames'] == 0
