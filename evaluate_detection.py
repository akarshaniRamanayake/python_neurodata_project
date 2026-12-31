"""
Scores the live detector against the injected artifacts (the answer key).

    python evaluate_detection.py                       # default recording
    python evaluate_detection.py path/to/file.bdf --rest 0 15

Steps:
    1. read the recording and add fake blinks and bad channels
       (artifact_injection.py, task 3), keeping the list of where they are
    2. replay it chunk by chunk through LivePipeline, as if it were live
    3. compare what the detector flagged with the answer key

Reports, as on our "How we'll know it works" slide:
    Caught  share of the injected artifacts the detector flagged
    Fast    delay between an artifact starting and its alert, in ms
    plus false alarms (flags that match nothing in the answer key).

If the file has a VEOG channel (the Shin imagery file does), extra blink flags
are also checked against real blinks seen on VEOG, since that recording was
not cleaned and still contains the participant's own blinks.
"""
import argparse

import numpy as np

from artifact_injection import inject_bad_channel, inject_blinks
from live_pipeline import LivePipeline
from live_preprocessing import CausalFilter, fix_channel_types
from simulator import EEGSimulator, read_eeg_file
from artifact_detection import pick_blink_channels

DEFAULT_FILE = "EEG/sub-1_ses-0imagery_task-imagery_run-0_eeg.bdf"
TOLERANCE = 0.1  # seconds of slack when matching a flag to an injected artifact


def inject_for_test(raw, rest_end, seed=42):
    """Adds blinks and two bad channels AFTER the resting window.

    Blink weights follow the frontal channels this recording actually has
    (AFp1/AFp2 in the Shin file, Fp1/Fp2 in the Sternberg file).
    """
    names = raw.ch_names
    front = [names[i] for i in pick_blink_channels(names)]
    weights = {ch: 1.0 for ch in front}
    for ch in ("F3", "F4", "F7", "F8"):
        weights.setdefault(ch, 0.4)
    duration = raw.n_times / raw.info["sfreq"]
    n_blinks = max(5, int(duration / 6))  # about one blink every 6 s
    raw, truth = inject_blinks(raw, weights, n_blinks=n_blinks, seed=seed)

    # bad channels: pick two channels that are not used for blink detection
    others = [c for c in names if c not in front]
    dead_ch, noisy_ch = others[0], others[len(others) // 2]
    t0 = rest_end + 5
    raw, dead = inject_bad_channel(raw, dead_ch, t0, t0 + 5, kind="dead")
    raw, noisy = inject_bad_channel(raw, noisy_ch, t0 + 15, t0 + 20, kind="noisy", seed=seed)
    return raw, truth + dead + noisy


def overlaps(a, b, tol=TOLERANCE):
    return a["start"] <= b["end"] + tol and b["start"] <= a["end"] + tol


def score(found, truth, rest_end):
    """Matches flags to the answer key. Only artifacts after the rest window
    count, because the detector is still calibrating during rest."""
    truth = [t for t in truth if t["start"] > rest_end]
    found = [f for f in found if f["start"] > rest_end]
    report = {}
    used = set()
    for kind in ("blink", "dead", "noisy"):
        tk = [t for t in truth if t["type"] == kind]
        hits, delays = 0, []
        for t in tk:
            for j, f in enumerate(found):
                if (j not in used and f["type"] == kind
                        and f["channel"] == t["channel"] and overlaps(f, t)):
                    hits += 1
                    used.add(j)
                    delays.append((f["noticed"] - t["start"]) * 1000)
                    break
        report[kind] = {"injected": len(tk), "caught": hits,
                        "median_delay_ms": float(np.median(delays)) if delays else None}
    extras = [f for j, f in enumerate(found) if j not in used]
    return report, extras


def real_blinks_from_veog(raw_original, sfreq, k=6.0):
    """Finds the participant's real blinks on the VEOG channel (offline check)."""
    raw = fix_channel_types(raw_original.copy())
    if "VEOG" not in raw.ch_names:
        return None
    x = raw.get_data(picks=["VEOG"])
    filt = CausalFilter(sfreq, 1, l_freq=1.0, h_freq=10.0, notch_freq=None)
    v = np.abs(filt.process(x)[0])
    thr = k * 1.4826 * np.median(np.abs(v - np.median(v)))
    above = np.flatnonzero(v > thr)
    if len(above) == 0:
        return []
    groups = np.split(above, np.where(np.diff(above) > int(0.15 * sfreq))[0] + 1)
    return [{"start": g[0] / sfreq, "end": g[-1] / sfreq} for g in groups]


def run(path, rest_start=0.0, rest_end=15.0, chunk_sec=0.25):
    original = read_eeg_file(path, keep_eog=True)
    raw = original.copy().pick("eeg")
    raw, truth = inject_for_test(raw, rest_end)

    sim = EEGSimulator(raw=raw, chunk_duration=chunk_sec)
    pipe = LivePipeline(sim.ch_names, sim.sfreq, rest_start=rest_start, rest_end=rest_end)
    t_last = 0.0
    while True:
        t_chunk, d_chunk = sim.get_next_chunk()
        if t_chunk is None:
            break
        pipe.process(t_chunk, d_chunk)
        t_last = float(t_chunk[-1])
    found = pipe.finish(t_last)

    report, extras = score(found, truth, rest_end)
    print(f"\nRecording: {path}")
    print(f"  {len(sim.ch_names)} EEG channels, {sim.sfreq:.0f} Hz, {t_last:.0f} s, "
          f"chunks of {chunk_sec * 1000:.0f} ms, resting window {rest_start:g}-{rest_end:g} s")
    print(f"  Blink channels: {[sim.ch_names[i] for i in pipe.detector.blink_idx]}")
    print(f"  Filter delay at 10 Hz: {pipe.filter.delay_ms(10.0):.0f} ms")
    print(f"  {'artifact':8s} {'injected':>9s} {'caught':>7s} {'median delay':>13s}")
    for kind, r in report.items():
        d = f"{r['median_delay_ms']:.0f} ms" if r["median_delay_ms"] is not None else "-"
        print(f"  {kind:8s} {r['injected']:9d} {r['caught']:7d} {d:>13s}")

    extra_blinks = [e for e in extras if e["type"] == "blink"]
    extra_bad = [e for e in extras if e["type"] != "blink"]
    print(f"  Extra flags: {len(extra_blinks)} blinks, {len(extra_bad)} bad-channel")
    veog = real_blinks_from_veog(original, sim.sfreq)
    if veog is not None and extra_blinks:
        real = sum(any(overlaps(e, v, 0.2) for v in veog) for e in extra_blinks)
        print(f"  Of the extra blink flags, {real} match real blinks on VEOG "
              f"(the participant's own blinks, not false alarms)")
    for e in extra_bad[:10]:
        print(f"    {e['type']} on {e['channel']}: {e['start']:.1f}-{e['end']:.1f} s")
    return report, extras


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default=DEFAULT_FILE)
    ap.add_argument("--rest", nargs=2, type=float, default=[0.0, 15.0],
                    metavar=("START", "END"), help="resting window in seconds")
    ap.add_argument("--chunk", type=float, default=0.25, help="chunk length in seconds")
    args = ap.parse_args()
    run(args.file, args.rest[0], args.rest[1], args.chunk)
