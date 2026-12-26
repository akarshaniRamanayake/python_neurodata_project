from eeg_loader import load_and_preprocess_bdf
from simulator import EEGSimulator

BDF_FILE_PATH = "EEG/sub-1_ses-0imagery_task-imagery_run-0_eeg.bdf"


def main():
    raw, events = load_and_preprocess_bdf(BDF_FILE_PATH, l_freq=1.0, h_freq=40.0)

    sim = EEGSimulator(raw=raw, chunk_duration=0.5)
    print("\n--- Starting Command-Line EEG Stream (First 15s) ---")

    for t_chunk, d_chunk in sim.stream(speed_multiplier=1.0):
        if t_chunk[-1] > 15.0:
            break
        mu_pwr = sim.compute_band_power(d_chunk, 8.0, 12.0)
        beta_pwr = sim.compute_band_power(d_chunk, 13.0, 30.0)
        print(
            f"t = {t_chunk[0]:6.2f}s | "
            f"Mu (8-12Hz): {mu_pwr:7.2f} uV²/Hz | "
            f"Beta (13-30Hz): {beta_pwr:7.2f} uV²/Hz"
        )

    print("\nOpening MNE interactive waveform browser... Close window to exit.")
    raw.plot(
        events=events,
        duration=10.0,
        n_channels=16,
        scalings="auto",
        title="Motor Imagery EEG Playback",
        block=True,
    )


if __name__ == "__main__":
    main()
