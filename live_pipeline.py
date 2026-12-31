"""
Puts tasks 2 and 4 together into one live pipeline.

For every chunk from EEGSimulator:
    1. causal band-pass + 50 Hz notch          (CausalFilter)
    2. learn the resting baseline at the start  (RestingBaseline)
    3. flag blinks and bad channels             (LiveArtifactDetector)
    4. average reference over the good channels (average_reference)

Bad channels are found BEFORE re-referencing, so a broken electrode does not
leak into every other channel through the average (as in the PREP pipeline).

Usage:
    pipe = LivePipeline(sim.ch_names, sim.sfreq, rest_start=0, rest_end=15)
    for t_chunk, d_chunk in sim.stream():
        clean_chunk, status = pipe.process(t_chunk, d_chunk)
"""
import numpy as np

from artifact_detection import LiveArtifactDetector
from live_preprocessing import CausalFilter, RestingBaseline, average_reference


class LivePipeline:
    def __init__(self, ch_names: list[str], sfreq: float, rest_start: float = 0.0,
                 rest_end: float = 15.0, l_freq: float = 1.0, h_freq: float = 40.0,
                 notch_freq: float | None = 50.0, **detector_kwargs):
        self.ch_names = list(ch_names)
        self.sfreq = sfreq
        n = len(self.ch_names)
        self.filter = CausalFilter(sfreq, n, l_freq=l_freq, h_freq=h_freq, notch_freq=notch_freq)
        self.baseline = RestingBaseline(n, sfreq, start=rest_start, end=rest_end)
        self.detector = LiveArtifactDetector(self.ch_names, sfreq, self.baseline, **detector_kwargs)
        self._now = 0.0

    def set_rest_window(self, start: float, end: float):
        """New resting window: recalibrates the baseline and the detector."""
        self.baseline.set_window(start, end)
        self.detector.reset()

    def reset(self):
        """Call when the stream restarts from 0 s."""
        self.filter.reset()
        self.baseline.reset()
        self.detector.reset()

    def process(self, t_chunk: np.ndarray, chunk: np.ndarray):
        """Returns (cleaned chunk, status dict) for one incoming chunk."""
        self._now = float(t_chunk[-1])
        filtered = self.filter.process(chunk)
        self.baseline.update(filtered, t_chunk)
        status = self.detector.update(filtered, t_chunk, raw_chunk=chunk)
        good = ~self.detector.bad if status["ready"] else None
        cleaned = average_reference(filtered, good)
        return cleaned, status

    def recently_good(self, hold_sec: float = 3.0) -> np.ndarray:
        """Channels that are OK now AND were not flagged in the last few seconds.

        Analyses that look back over a window (like the 3 s load index) still
        hold the bad stretch for a while after a channel recovers, so a channel
        stays excluded for `hold_sec` after its flag ends.
        """
        good = ~self.detector.bad.copy()
        if self.detector.events:
            now = self._now
            for e in self.detector.events:
                if e["channel"] is not None and now - e["end"] < hold_sec:
                    good[self.ch_names.index(e["channel"])] = False
        return good

    def finish(self, t_end: float) -> list[dict]:
        """Closes open events at the end of the recording; returns all events."""
        self.detector.finish(t_end)
        return self.detector.events
