import mne
import numpy as np


def load_and_preprocess_bdf(file_path: str, l_freq: float = 1.0, h_freq: float = 40.0):
    """Loads a BioSemi BDF file, applies bandpass filtering, and extracts events."""
    print(f"Loading recording from: {file_path}")
    raw = mne.io.read_raw_bdf(file_path, preload=True, verbose=False)

    events = None
    try:
        events = mne.find_events(raw, shortest_event=1, verbose=False)
        events[:, 2] &= (2**16 - 1)
        print(f"Found {len(events)} trigger events. Unique IDs: {np.unique(events[:, 2])}")
    except ValueError:
        print("No trigger events found on Status channel.")

    raw.pick("eeg")
    raw.set_eeg_reference("average", projection=False, verbose=False)
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)

    return raw, events
