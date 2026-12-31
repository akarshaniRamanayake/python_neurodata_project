"""
Task 4: live blink and bad-channel detection.

LiveArtifactDetector looks at each new chunk of filtered EEG and compares it
with the resting baseline from live_preprocessing.RestingBaseline. It only
uses data that has already arrived.

Blinks
    A blink is a large, slow UPWARD bump on the electrodes just above the eyes
    (the eye works like a small battery, and the eyelid moving over it makes
    the forehead electrodes more positive). Blinks are slow, and the main
    1-40 Hz filter warps them into an up-then-down wave (Widmann et al., 2015
    warn about this), so blinks get their own gentler filter: 0.3-10 Hz,
    2nd order, applied to the raw frontal channels. We average those channels
    (in units of their resting size) and call it a blink when that average
    goes above `blink_k`. Only upward bumps count, and nearby crossings are
    merged into one blink. (Kobler et al., 2020 is a more advanced live method
    that removes eye artifacts; here we only need to flag them.)

Bad channels (simple versions of the PREP tests, Bigdely-Shamlo et al., 2015)
    dead   the channel's raw (unfiltered) signal over the last `window_sec`
           is almost flat: smaller than `flat_ratio` times its resting size
           (a disconnected electrode). The raw signal is used because the
           filter keeps "ringing" for a second or two after a channel drops.
    noisy  its size goes above `noisy_ratio` times its resting size and stays
           there for `noisy_min_sec` (a loose or noisy electrode). Size is
           measured robustly (from the median), and time during a blink does
           not count, so blinks are not mistaken for noisy channels.

Every event records when it started and when the detector first noticed it,
so we can measure how fast the alert comes.
"""
import numpy as np

from live_preprocessing import CausalFilter

FRONTAL_PRIORITY = ["Fp1", "Fp2", "AFp1", "AFp2", "Fpz", "AF3", "AF4", "AF7", "AF8"]


def pick_blink_channels(ch_names: list[str]) -> list[int]:
    """Channels closest to the eyes; falls back to F-channels, then channel 0."""
    idx = [ch_names.index(c) for c in FRONTAL_PRIORITY if c in ch_names]
    if not idx:
        idx = [i for i, c in enumerate(ch_names) if c.upper().startswith("F")][:2]
    return idx or [0]


class LiveArtifactDetector:
    def __init__(self, ch_names: list[str], sfreq: float, baseline,
                 blink_k: float = 8.0, merge_gap_sec: float = 0.15,
                 min_blink_sec: float = 0.04, window_sec: float = 0.5,
                 flat_ratio: float = 0.1, noisy_ratio: float = 4.0,
                 noisy_min_sec: float = 1.0):
        self.ch_names = list(ch_names)
        self.sfreq = sfreq
        self.baseline = baseline
        self.blink_idx = pick_blink_channels(self.ch_names)
        self.blink_filter = CausalFilter(sfreq, len(self.blink_idx), l_freq=0.3,
                                         h_freq=10.0, order=2, notch_freq=None)
        self.blink_k = blink_k
        self.merge_gap = int(merge_gap_sec * sfreq)
        self.min_blink = max(1, int(min_blink_sec * sfreq))
        self.window_samples = max(4, int(window_sec * sfreq))
        self.flat_ratio = flat_ratio
        self.noisy_ratio = noisy_ratio
        self.noisy_min_sec = noisy_min_sec
        self.reset()

    def reset(self):
        n = len(self.ch_names)
        self.buffer = np.zeros((n, self.window_samples))      # filtered
        self.raw_buffer = np.zeros((n, self.window_samples))  # unfiltered
        self.filled = 0
        self.events: list[dict] = []
        self.blink_filter.reset()
        self._blink_rest: list[np.ndarray] = []
        self._blink_center = None
        self._blink_scale = None
        # blink state, carried across chunks
        self._blink_start = None      # time the current blink started
        self._blink_noticed = None    # time the detector first flagged it
        self._blink_last_above = None # last sample above threshold
        self._blink_len = 0
        # bad-channel state: channel -> (kind, start time, noticed time)
        self._bad_open: dict[int, list] = {}
        self._noisy_since = np.full(n, np.nan)
        self.bad = np.zeros(n, dtype=bool)

    # ------------------------------------------------------------------ main
    def update(self, chunk: np.ndarray, t_chunk: np.ndarray,
               raw_chunk: np.ndarray | None = None) -> dict:
        """Checks one filtered chunk. Returns the live status for the screen.

        raw_chunk is the same chunk before filtering (used for dead channels).
        Without it, dead channels are checked on the filtered data instead.

        status = {"ready": bool, "blink": bool, "bad": {channel: kind},
                  "new_events": [finished events]}
        """
        before = len(self.events)
        raw_chunk = chunk if raw_chunk is None else raw_chunk
        # the blink filter runs on every chunk so its state stays continuous
        frontal = self.blink_filter.process(raw_chunk[self.blink_idx])
        if not self.baseline.ready:
            self._collect_blink_rest(frontal, t_chunk)
            return {"ready": False, "blink": False, "bad": {}, "new_events": []}
        if self._blink_scale is None:
            self._finish_blink_rest(frontal)

        self._push(chunk, raw_chunk)
        now = float(t_chunk[-1])
        self._check_blinks(frontal, t_chunk, now)
        self._check_bad_channels(now)

        return {
            "ready": True,
            "blink": self._blink_start is not None,
            "bad": {self.ch_names[i]: v[0] for i, v in self._bad_open.items()},
            "new_events": self.events[before:],
        }

    def finish(self, t_end: float):
        """Closes anything still open when the recording ends."""
        if self._blink_start is not None:
            self._close_blink(t_end)
        for ch in list(self._bad_open):
            self._close_bad(ch, t_end)

    # ----------------------------------------------------------- bad channels
    def _push(self, chunk, raw_chunk):
        n_new = chunk.shape[1]
        for name, new in (("buffer", chunk), ("raw_buffer", raw_chunk)):
            buf = getattr(self, name)
            if n_new >= self.window_samples:
                buf = new[:, -self.window_samples:].copy()
            else:
                buf = np.roll(buf, -n_new, axis=1)
                buf[:, -n_new:] = new
            setattr(self, name, buf)
        self.filled = min(self.window_samples, self.filled + n_new)

    def _check_bad_channels(self, now):
        if self.filled < self.window_samples:
            return
        scale = self.baseline.scale
        flat = self.raw_buffer.std(axis=1) / scale
        med = np.median(self.buffer, axis=1, keepdims=True)
        robust = 1.4826 * np.median(np.abs(self.buffer - med), axis=1) / scale
        blinking = self._blink_start is not None
        window_start = now - self.window_samples / self.sfreq

        for ch in range(len(self.ch_names)):
            kind = None
            if flat[ch] < self.flat_ratio:
                kind = "dead"
                self._noisy_since[ch] = np.nan
            elif robust[ch] > self.noisy_ratio and not blinking:
                # A channel only counts as noisy if it stays big for a while,
                # counted from when it was first seen big.
                if np.isnan(self._noisy_since[ch]):
                    self._noisy_since[ch] = now
                if now - self._noisy_since[ch] >= self.noisy_min_sec:
                    kind = "noisy"
            elif not blinking:
                self._noisy_since[ch] = np.nan
            open_ev = self._bad_open.get(ch)
            if blinking and open_ev and open_ev[0] == "noisy" and kind is None:
                kind = "noisy"  # keep an open noisy flag through a blink

            if kind and not open_ev:
                start = window_start if kind == "dead" else self._noisy_since[ch] - self.window_samples / self.sfreq
                self._bad_open[ch] = [kind, float(start), now]
            elif open_ev and kind != open_ev[0]:
                self._close_bad(ch, now)
                if kind:
                    self._bad_open[ch] = [kind, window_start, now]

        self.bad[:] = False
        for ch in self._bad_open:
            self.bad[ch] = True

    def _close_bad(self, ch, t_end):
        kind, start, noticed = self._bad_open.pop(ch)
        self.events.append({"type": kind, "channel": self.ch_names[ch],
                            "start": start, "end": t_end, "noticed": noticed})

    # ----------------------------------------------------------------- blinks
    def _collect_blink_rest(self, frontal, t_chunk):
        inside = (t_chunk >= self.baseline.start) & (t_chunk <= self.baseline.end)
        if inside.any():
            self._blink_rest.append(frontal[:, inside])

    def _finish_blink_rest(self, frontal):
        """Resting level and size of each frontal channel on the blink filter.
        Uses the median of short-window sizes, like RestingBaseline."""
        rest = np.concatenate(self._blink_rest, axis=1) if self._blink_rest else frontal
        w = self.window_samples
        n_win = max(1, rest.shape[1] // w)
        windows = rest[:, : n_win * w].reshape(rest.shape[0], n_win, -1)
        self._blink_center = np.median(rest, axis=1)
        self._blink_scale = np.maximum(np.median(windows.std(axis=2), axis=1), 1e-12)
        self._blink_rest = []

    def _blink_signal(self, frontal):
        keep = [k for k, i in enumerate(self.blink_idx) if not self.bad[i]]
        keep = keep or list(range(len(self.blink_idx)))
        z = ((frontal[keep] - self._blink_center[keep, None])
             / self._blink_scale[keep, None])
        return z.mean(axis=0)

    def _check_blinks(self, frontal, t_chunk, now):
        above = self._blink_signal(frontal) > self.blink_k
        for i in np.flatnonzero(above):
            t = float(t_chunk[i])
            if self._blink_start is None:
                self._blink_start = t
                self._blink_len = 0
            elif (t - self._blink_last_above) * self.sfreq > self.merge_gap:
                self._close_blink(self._blink_last_above)
                self._blink_start = t
                self._blink_len = 0
            self._blink_last_above = t
            self._blink_len += 1
            if self._blink_noticed is None and self._blink_len >= self.min_blink:
                self._blink_noticed = now  # flagged at the end of this chunk

        # close a blink once the gap after it is long enough
        if (self._blink_start is not None
                and (now - self._blink_last_above) * self.sfreq > self.merge_gap):
            self._close_blink(self._blink_last_above)

    def _close_blink(self, end):
        if self._blink_len >= self.min_blink:
            self.events.append({"type": "blink", "channel": None,
                                "start": self._blink_start, "end": float(end),
                                "noticed": self._blink_noticed})
        self._blink_start = None
        self._blink_noticed = None
        self._blink_len = 0
