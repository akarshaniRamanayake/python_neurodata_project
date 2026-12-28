import mne
import numpy as np


def _to_raw(data, raw):
    """Builds a new Raw object, so the original recording is unchanged."""
    new_raw = mne.io.RawArray(data, raw.info.copy(), verbose=False)
    new_raw.set_annotations(raw.annotations)
    return new_raw

def inject_blinks(raw, weights, n_blinks=10, amplitude=150e-6,
                  duration=0.3, seed=42):
    """Adds blinks. weights maps channel name -> strength (0 to 1)."""
    data = raw.get_data()
    sfreq = raw.info["sfreq"]
    rng = np.random.default_rng(seed)

    n = int(duration * sfreq)
    blink = amplitude * np.hanning(n)
    w = np.array([weights.get(ch, 0.05) for ch in raw.ch_names])

    # One blink per slot, so they never overlap
    slots = np.linspace(0, data.shape[1], n_blinks + 1).astype(int)
    if slots[1] <= n:
        raise ValueError("Too many blinks for this recording length.")

    truth = []
    for i in range(n_blinks):
        start = int(rng.integers(slots[i], slots[i + 1] - n))
        data[:, start:start + n] += np.outer(w, blink)
        truth.append({"type": "blink", "channel": None,
                      "start": start / sfreq, "end": (start + n) / sfreq})
    return _to_raw(data, raw), truth


def inject_bad_channel(raw, ch_name, start, end, kind="dead",
                       amplitude=100e-6, seed=42):
    """Makes one channel "dead", "noisy" or "drift" from start to end (s)."""
    data = raw.get_data()
    sfreq = raw.info["sfreq"]
    row = raw.ch_names.index(ch_name)
    a = int(start * sfreq)
    b = min(int(end * sfreq), data.shape[1])
    if not 0 <= a < b:
        raise ValueError("start and end must be inside the recording.")

    if kind == "dead":
        data[row, a:b] = 0.0
    elif kind == "noisy":
        rng = np.random.default_rng(seed)
        data[row, a:b] += amplitude * rng.standard_normal(b - a)
    elif kind == "drift":
        data[row, a:b] += np.linspace(0, amplitude, b - a)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    truth = [{"type": kind, "channel": ch_name,
              "start": a / sfreq, "end": b / sfreq}]
    return _to_raw(data, raw), truth

def add_test_artifacts(raw):
    """Step 1.5: adds blinks, a dead channel and a noisy channel."""
    weights = {"AFp1": 1.0, "AFp2": 1.0, "F7": 0.6, "F3": 0.6}
    raw, blinks = inject_blinks(raw, weights, n_blinks=100)
    raw, dead = inject_bad_channel(raw, "F7", 10, 15, kind="dead")
    raw, noisy = inject_bad_channel(raw, "F3", 20, 25, kind="noisy")
    return raw, blinks + dead + noisy