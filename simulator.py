import time
import mne
import numpy as np
from scipy.signal import welch

#def load_eeg_file(file_path: str, l_freq: float = 1.0, h_freq: float = 40.0):
#    """Loads a BioSemi BDF file, applies filtering, and returns the MNE Raw object."""
#    raw = mne.io.read_raw_bdf(file_path, preload=True, verbose=False)

#    try:
#        events = mne.find_events(raw, shortest_event=1, verbose=False)
#        events[:, 2] &= (2**16 - 1)
#    except ValueError:
#        pass

#    raw.pick("eeg")
#    raw.set_eeg_reference("average", projection=False, verbose=False)
#    raw = filter_raw(raw)
#    return raw
def read_eeg_file(file_path: str, keep_eog: bool = False):
    """Step 1: opens a BDF recording and keeps only the EEG channels.

    Eye (VEOG, HEOG) and heart (ECG) channels are often stored as EEG, so they
    are relabelled first; otherwise they get mixed into the average reference.
    keep_eog=True keeps those channels (useful for checking real blinks).
    """
    from live_preprocessing import fix_channel_types
    raw = mne.io.read_raw_bdf(file_path, preload=True, verbose=False)
    fix_channel_types(raw)
    if not keep_eog:
        raw.pick("eeg")
    return raw


def clean_eeg(raw):
    """Step 2: average reference and band-pass filter. Returns a new Raw."""
    raw = raw.copy()
    raw.set_eeg_reference("average", projection=False, verbose=False)
    raw.filter(l_freq=1.0, h_freq=40.0, verbose=False)
    return raw


def load_eeg_file(file_path: str):
    """Reads and cleans a recording, without artifacts."""
    return clean_eeg(read_eeg_file(file_path))

def generate_synthetic_eeg(
    duration: float = 10.0,
    sfreq: float = 256.0,
    n_channels: int = 8,
    ch_names: list[str] | None = None,
):
    """Generates a synthetic MNE RawArray with Alpha (10 Hz) and Beta (20 Hz) waves."""
    n_samples = int(duration * sfreq)
    times = np.arange(n_samples) / sfreq
    rng = np.random.default_rng(42)

    data = np.zeros((n_channels, n_samples))
    for ch in range(n_channels):
        alpha = 15e-6 * np.sin(2 * np.pi * 10.0 * times + ch * 0.3)
        beta = 8e-6 * np.sin(2 * np.pi * 20.0 * times + ch * 0.5)
        noise = 5e-6 * rng.standard_normal(n_samples)
        data[ch] = alpha + beta + noise

    if ch_names is None:
        ch_names = [f"EEG {i + 1}" for i in range(n_channels)]

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(data, info, verbose=False)


class EEGSimulator:
    """Streams real or synthetic MNE EEG data in real-time chunks."""

    def __init__(self, raw=None, file_path: str | None = None, chunk_duration: float = 0.5):
        if raw is not None:
            self.raw = raw
        elif file_path is not None:
            self.raw = load_eeg_file(file_path)
        else:
            self.raw = generate_synthetic_eeg()

        self.sfreq = float(self.raw.info["sfreq"])
        self.ch_names = list(self.raw.ch_names)
        data, times = self.raw.get_data(return_times=True)
        self.data: np.ndarray = np.asarray(data)
        self.times: np.ndarray = np.asarray(times)
        self.chunk_duration = chunk_duration
        self.chunk_samples = max(1, int(self.sfreq * chunk_duration))
        self.cursor = 0       

    def reset(self):
        """Resets the stream pointer back to the start."""
        self.cursor = 0

    def get_next_chunk(self):
        """Returns the next (times_chunk, data_chunk) tuple, or (None, None) at EOF."""
        if self.cursor >= self.data.shape[1]:
            return None, None

        end = min(self.cursor + self.chunk_samples, self.data.shape[1])
        t_chunk = self.times[self.cursor:end]
        d_chunk = self.data[:, self.cursor:end]
        self.cursor = end
        return t_chunk, d_chunk

    def compute_band_power(self, chunk: np.ndarray, fmin: float, fmax: float) -> float:
        """Computes mean Power Spectral Density (uV^2/Hz) in the given frequency band."""
        nperseg = min(chunk.shape[1], int(self.sfreq))
        if nperseg < 4:
            return 0.0
        freqs, psd = welch(chunk, fs=self.sfreq, nperseg=nperseg, axis=-1)
        mask = (freqs >= fmin) & (freqs <= fmax)
        return float(np.mean(psd[:, mask]) * 1e12)

    def stream(self, speed_multiplier: float = 1.0):
        """Generator yielding chunks paced at real-time speed."""
        self.reset()
        while True:
            loop_start = time.perf_counter()
            t_chunk, d_chunk = self.get_next_chunk()
            if t_chunk is None or d_chunk is None:
                break

            yield t_chunk, d_chunk

            elapsed = time.perf_counter() - loop_start
            sleep_time = (self.chunk_duration / speed_multiplier) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
