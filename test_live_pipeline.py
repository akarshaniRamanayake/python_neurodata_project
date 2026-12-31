"""
Checks for tasks 2 and 4. Run with:  python -m pytest test_live_pipeline.py
Uses synthetic EEG only, so it runs in a few seconds without the BDF files.
"""
import numpy as np

from artifact_injection import inject_bad_channel, inject_blinks
from live_pipeline import LivePipeline
from live_preprocessing import (CausalFilter, RestingBaseline, average_reference)
from simulator import EEGSimulator, generate_synthetic_eeg

SFREQ = 256.0


def _stream(raw, pipe, chunk_sec=0.25):
    sim = EEGSimulator(raw=raw, chunk_duration=chunk_sec)
    t_last = 0.0
    while True:
        t, d = sim.get_next_chunk()
        if t is None:
            break
        pipe.process(t, d)
        t_last = float(t[-1])
    return pipe.finish(t_last)


# ---------------------------------------------------------------- task 2
def test_filter_in_chunks_equals_filter_in_one_go():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 2000))
    whole = CausalFilter(SFREQ, 4).process(x)
    f = CausalFilter(SFREQ, 4)
    pieces = np.concatenate([f.process(x[:, i:i + 64]) for i in range(0, 2000, 64)], axis=1)
    assert np.allclose(whole, pieces)


def test_filter_never_uses_future_samples():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 1000))
    y = x.copy()
    y[:, 600:] += 100.0  # change only the future
    fx = CausalFilter(SFREQ, 2).process(x)
    fy = CausalFilter(SFREQ, 2).process(y)
    assert np.allclose(fx[:, :600], fy[:, :600])


def test_filter_removes_slow_drift_and_keeps_alpha():
    t = np.arange(int(20 * SFREQ)) / SFREQ
    drift = 50 * t / t[-1]                       # slow ramp
    alpha = np.sin(2 * np.pi * 10 * t)           # 10 Hz rhythm
    out = CausalFilter(SFREQ, 1).process((drift + alpha)[None, :])[0]
    tail = out[int(10 * SFREQ):]                 # after the filter settles
    assert abs(tail.mean()) < 0.1                # drift gone
    assert 0.8 < tail.std() / alpha.std() < 1.2  # alpha kept


def test_filter_delay_is_small():
    assert CausalFilter(SFREQ, 1).delay_ms(10.0) < 50


def test_baseline_is_robust_to_a_broken_stretch_during_rest():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((3, int(15 * SFREQ)))
    x[0, : int(4 * SFREQ)] = 0.0                 # channel 0 dead for 4 of 15 s
    t = np.arange(x.shape[1]) / SFREQ
    base = RestingBaseline(3, SFREQ, start=0, end=14)
    base.update(x, t)
    assert base.ready
    assert np.allclose(base.scale, 1.0, atol=0.15)


def test_euclidean_alignment_whitens_the_resting_covariance():
    rng = np.random.default_rng(3)
    mix = rng.standard_normal((4, 4))
    x = mix @ rng.standard_normal((4, int(20 * SFREQ)))
    t = np.arange(x.shape[1]) / SFREQ
    base = RestingBaseline(4, SFREQ, start=0, end=19)
    base.update(x, t)
    W = base.alignment_matrix()
    assert np.allclose(W @ base.covariance @ W.T, np.eye(4), atol=1e-6)


def test_average_reference_leaves_out_bad_channels():
    x = np.ones((3, 10))
    x[2] = 1000.0                                # broken channel
    out = average_reference(x, good=np.array([True, True, False]))
    assert np.allclose(out[:2], 0.0)


# ---------------------------------------------------------------- task 4
def test_clean_synthetic_recording_gives_no_flags():
    raw = generate_synthetic_eeg(duration=60.0, sfreq=SFREQ)
    pipe = LivePipeline(raw.ch_names, SFREQ, rest_start=0, rest_end=15)
    assert _stream(raw, pipe) == []


def test_finds_injected_blinks_and_bad_channels():
    raw = generate_synthetic_eeg(duration=90.0, sfreq=SFREQ)
    raw, blinks = inject_blinks(raw, {"EEG 1": 1.0, "EEG 2": 0.6}, n_blinks=12, seed=7)
    raw, dead = inject_bad_channel(raw, "EEG 5", 40, 45, kind="dead")
    raw, noisy = inject_bad_channel(raw, "EEG 7", 60, 66, kind="noisy")
    pipe = LivePipeline(raw.ch_names, SFREQ, rest_start=0, rest_end=15)
    found = _stream(raw, pipe)

    blinks = [b for b in blinks if b["start"] > 15]  # still calibrating before
    found_blinks = [f for f in found if f["type"] == "blink"]
    caught = sum(any(f["start"] <= b["end"] and b["start"] <= f["end"] for f in found_blinks)
                 for b in blinks)
    assert caught == len(blinks)
    assert len(found_blinks) == len(blinks)        # no extra blinks

    assert any(f["type"] == "dead" and f["channel"] == "EEG 5" for f in found)
    assert any(f["type"] == "noisy" and f["channel"] == "EEG 7" for f in found)
    for f in found:                                 # alerts come after the start
        assert f["noticed"] >= f["start"]
