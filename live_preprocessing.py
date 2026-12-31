"""
Task 2: causal filtering and the resting baseline.

Everything here works chunk by chunk and only ever uses samples that have
already arrived, so it can run on a live stream. This replaces filtering the
whole recording before streaming, which quietly looks at future samples.

Pieces:
    fix_channel_types  mark eye (VEOG, HEOG) and heart (ECG) channels so they
                       are not treated as EEG
    CausalFilter       band-pass (+ optional 50 Hz notch) that keeps its state
                       between chunks (Widmann et al., 2015)
    RestingBaseline    learns each channel's normal level from a resting window
                       at the start of the recording, then gives z-scores and,
                       optionally, a Euclidean-alignment matrix (He & Wu, 2020)
    average_reference  live average reference that leaves out bad channels
                       (the order used by the PREP pipeline, Bigdely-Shamlo 2015)
"""
import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, sosfreqz, tf2sos

EOG_NAMES = {"VEOG", "HEOG", "EOG", "VEOGL", "VEOGR", "HEOGL", "HEOGR"}
ECG_NAMES = {"ECG", "EKG"}


def fix_channel_types(raw):
    """Marks eye and heart channels with their real type (in place).

    Some files label every channel as EEG. Then raw.pick("eeg") keeps VEOG,
    HEOG and ECG, and they get mixed into the average reference.
    """
    mapping = {}
    for ch in raw.ch_names:
        if ch.upper() in EOG_NAMES:
            mapping[ch] = "eog"
        elif ch.upper() in ECG_NAMES:
            mapping[ch] = "ecg"
    if mapping:
        raw.set_channel_types(mapping, verbose=False)
    return raw


class CausalFilter:
    """Butterworth band-pass (and optional notch) applied chunk by chunk.

    The filter state is carried from one chunk to the next, so filtering the
    stream in pieces gives exactly the same result as filtering it in one go,
    and no output sample ever depends on a future input sample.
    """

    def __init__(self, sfreq: float, n_channels: int, l_freq: float = 1.0,
                 h_freq: float = 40.0, order: int = 4, notch_freq: float | None = 50.0):
        self.sfreq = sfreq
        self.n_channels = n_channels
        nyq = sfreq / 2.0
        h_freq = min(h_freq, 0.9 * nyq)  # stay below the Nyquist frequency
        sos = butter(order, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")
        if notch_freq is not None and notch_freq < nyq:
            b, a = iirnotch(notch_freq, Q=30.0, fs=sfreq)
            sos = np.vstack([sos, tf2sos(b, a)])
        self.sos = sos
        self.l_freq, self.h_freq = l_freq, h_freq
        self.reset()

    def reset(self):
        """Forgets the filter state (call when the stream restarts)."""
        self.zi = None

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Filters one chunk of shape (n_channels, n_samples)."""
        if self.zi is None:
            # Start the filter as if the signal had always been at its first
            # value. This avoids a big jump at the start of the stream.
            base = sosfilt_zi(self.sos)                       # (n_sections, 2)
            self.zi = base[:, None, :] * chunk[None, :, :1]   # (n_sections, n_ch, 2)
        out, self.zi = sosfilt(self.sos, chunk, axis=-1, zi=self.zi)
        return out

    def delay_ms(self, freq: float = 10.0) -> float:
        """How late the filter output is at a given frequency, in milliseconds.

        Worked out from how fast the filter's phase changes around `freq`
        (the group delay).
        """
        df = 0.01
        _, h = sosfreqz(self.sos, worN=[freq - df, freq + df], fs=self.sfreq)
        phase = np.unwrap(np.angle(h))
        delay_sec = -(phase[1] - phase[0]) / (2 * np.pi * 2 * df)
        return float(delay_sec * 1000.0)


class RestingBaseline:
    """Learns each channel's normal level from a resting window.

    Feed it filtered chunks. While the stream is inside [start, end] seconds it
    collects data; once the stream passes `end` it computes, for each channel:
        center  typical value (median)
        scale   typical size of the signal: the median of the standard
                deviations of short windows. Using the median means a few
                blinks or a few seconds of a broken electrode during rest do
                not spoil the baseline.
    It also keeps the average covariance of the resting data, used for
    Euclidean alignment.
    """

    def __init__(self, n_channels: int, sfreq: float, start: float = 0.0,
                 end: float = 15.0, window_sec: float = 0.5):
        self.n_channels = n_channels
        self.sfreq = sfreq
        self.window_samples = max(4, int(window_sec * sfreq))
        self.set_window(start, end)

    def set_window(self, start: float, end: float):
        """Chooses a new resting window and starts calibrating again."""
        self.start = start
        self.end = max(start + 1.0, end)
        self.reset()

    def reset(self):
        self._pieces: list[np.ndarray] = []
        self.center = None
        self.scale = None
        self.covariance = None
        self.ready = False

    def update(self, chunk: np.ndarray, t_chunk: np.ndarray) -> bool:
        """Collects resting data. Returns True once the baseline is ready."""
        if self.ready:
            return True
        inside = (t_chunk >= self.start) & (t_chunk <= self.end)
        if inside.any():
            self._pieces.append(chunk[:, inside])
        if t_chunk[-1] > self.end and self._pieces:
            self._finish()
        return self.ready

    def _finish(self):
        data = np.concatenate(self._pieces, axis=1)
        n_win = data.shape[1] // self.window_samples
        if n_win < 2:
            return  # not enough resting data yet
        windows = data[:, : n_win * self.window_samples].reshape(
            self.n_channels, n_win, self.window_samples)
        self.center = np.median(data, axis=1)
        self.scale = np.maximum(np.median(windows.std(axis=2), axis=1), 1e-12)
        covs = [np.cov(windows[:, i, :]) for i in range(n_win)]
        self.covariance = np.mean(covs, axis=0)
        self._pieces = []
        self.ready = True

    def zscore(self, chunk: np.ndarray) -> np.ndarray:
        """Expresses each channel in units of its resting size."""
        return (chunk - self.center[:, None]) / self.scale[:, None]

    def alignment_matrix(self, channels: np.ndarray | None = None) -> np.ndarray:
        """Euclidean alignment (He & Wu, 2020): the matrix R^(-1/2).

        Multiplying data by it makes the resting covariance the identity, so
        recordings (or people) with different baselines become comparable.
        Pass a boolean mask to use only some channels (for example, good ones).
        """
        cov = self.covariance
        if channels is not None:
            cov = cov[np.ix_(channels, channels)]
        vals, vecs = np.linalg.eigh(cov)
        # An average reference makes the covariance slightly rank-deficient,
        # so tiny eigenvalues are clipped instead of inverted.
        vals = np.maximum(vals, vals.max() * 1e-6)
        return vecs @ np.diag(vals ** -0.5) @ vecs.T


def average_reference(chunk: np.ndarray, good: np.ndarray | None = None) -> np.ndarray:
    """Subtracts the mean of the good channels from every channel.

    Each output sample uses only the same moment in time, so this is causal.
    Bad channels are left out of the mean so one broken electrode cannot leak
    into all the others.
    """
    if good is None or not good.any():
        good = np.ones(chunk.shape[0], dtype=bool)
    return chunk - chunk[good].mean(axis=0, keepdims=True)
