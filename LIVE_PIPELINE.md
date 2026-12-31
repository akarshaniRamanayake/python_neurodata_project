# Live filtering and artifact detection (tasks 2 and 4)

Before this change, the recording was filtered as a whole before streaming
started. That filter looks at future samples, which a live system can't do.
Now every chunk is cleaned as it arrives, using only past samples.

## What happens to each chunk

```
chunk from EEGSimulator
  -> causal band-pass 1-40 Hz + 50 Hz notch     (task 2, CausalFilter)
  -> resting baseline, learned in the first 15 s (task 2, RestingBaseline)
  -> blink and bad-channel check                 (task 4, LiveArtifactDetector)
  -> average reference over the good channels    (task 2, average_reference)
  -> display, band power, cognitive load monitor
```

Bad channels are found before re-referencing, so one broken electrode does not
leak into every other channel (the same order as the PREP pipeline).

## Files

| File | What it does |
| --- | --- |
| `live_preprocessing.py` | Task 2: causal filter that keeps its state between chunks, resting baseline (robust to a few blinks or a broken stretch during rest), optional Euclidean alignment matrix, live average reference, and relabelling of VEOG/HEOG/ECG so they are not treated as EEG |
| `artifact_detection.py` | Task 4: live blink detection on the frontal channels, dead and noisy channel detection; every event records when it started and when it was noticed |
| `live_pipeline.py` | Puts the pieces above together; one call per chunk |
| `evaluate_detection.py` | Injects fake blinks and bad channels, replays the recording live, and scores the detector against the answer key |
| `test_live_pipeline.py` | 9 automated checks on synthetic data (`python -m pytest test_live_pipeline.py`) |
| `simulator.py` (changed) | `read_eeg_file` relabels eye and heart channels before keeping EEG |
| `ui.py` (changed) | Streams the raw recording through `LivePipeline`; new artifact indicator (calibrating / Signal OK / BLINK / Bad channel); the resting window spin boxes set both the load baseline and the artifact baseline; the load index leaves out flagged channels (see below) |

## Design choices

- **Filter:** 4th-order Butterworth band-pass, 1-40 Hz, plus a 50 Hz notch,
  causal (Widmann et al., 2015). Its delay at 10 Hz is about 14 ms.
- **Blinks get their own filter.** The 1-40 Hz filter warps slow blinks into an
  up-then-down wave, and the dip was being counted as a second blink. Blinks
  are detected on a gentler 0.3-10 Hz, 2nd-order filter of the raw frontal
  channels, counting only upward bumps above 8 times the resting size.
- **Dead channels** are checked on the unfiltered signal, because the filter
  keeps ringing for 1-2 s after an electrode drops out.
- **Noisy channels** must stay noisy for 1 s, and time during a blink does not
  count, so blinks are not mistaken for noisy channels.
- **Resting baseline:** each channel's size is the median of 0.5 s window
  sizes, so a few blinks or a few seconds of a broken electrode during rest do
  not spoil it.

## Connection to the load index

A noisy frontal channel looks like a rise in theta, so before this change a
noisy F3 pushed the load indicator to HIGH LOAD (z = +6). `CognitiveLoadMonitor.update`
now takes an optional mask of good channels and leaves flagged channels out.
A channel stays excluded for 3 s after its flag ends, because the load index
looks back over a 3 s window. With this, the same noisy stretch keeps z
between -1.1 and 0.

## Results (`python evaluate_detection.py <file>`)

Fake artifacts are injected after the 15 s resting window; chunks of 250 ms.

| Recording | Blinks caught | Dead caught | Noisy caught | Median alert delay (blink / dead / noisy) | Extra flags |
| --- | --- | --- | --- | --- | --- |
| Sternberg sub-025 (already cleaned) | 118 / 118 | 1 / 1 | 1 / 1 | 238 / 499 / 1999 ms | none |
| Shin imagery sub-1 (raw) | 97 / 98 | 1 / 1 | 1 / 1 | 220 / 495 / 1495 ms | 80 blinks, 20 noisy-channel flags |

The Shin file is raw, so it still has the participant's own artifacts.
78 of the 80 extra blink flags line up with real blinks on the VEOG channel,
and every extra noisy-channel flag lines up with a burst of real eye or body
movement (VEOG/HEOG at 5-14 times their resting level). Of the events seen on
VEOG, the detector flags about 63%. VEOG also picks up up-and-down eye
movements, not only blinks, so that number mixes the two.

## Limits

- Nothing can be flagged during the resting window, because the detector is
  still learning what normal looks like.
- Slow drift is removed by the 1 Hz high-pass, so it cannot distort the load
  index, but it is not flagged as its own event.
- Thresholds (`blink_k`, `flat_ratio`, `noisy_ratio`, `noisy_min_sec`) were
  checked on these two recordings only.

## References

- Widmann, Schröger & Maess (2015). Digital filter design for electrophysiological data. *J. Neurosci. Methods* 250, 34-46.
- Bigdely-Shamlo et al. (2015). The PREP pipeline. *Front. Neuroinform.* 9, 16.
- He & Wu (2020). Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach. *IEEE Trans. Biomed. Eng.* 67(2), 399-410.
- Kobler et al. (2020). Corneo-retinal-dipole and eyelid-related eye artifacts can be corrected offline and online in electroencephalographic and magnetoencephalographic signals. *NeuroImage* 218, 117000.
