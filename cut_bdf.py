import os
import sys
import numpy as np
import pyedflib


def get_float_input(prompt, min_val, max_val):
    """Prompt the user until a valid float within [min_val, max_val] is entered."""
    while True:
        try:
            value = float(input(prompt).strip())
            if min_val <= value <= max_val:
                return value
            print(f"Please enter a value between {min_val:.2f} and {max_val:.2f}.")
        except ValueError:
            print("Invalid input. Please enter a number.")


def cut_bdf(input_path, output_path=None):
    if not os.path.isfile(input_path):
        print(f"Error: File not found: {input_path}")
        return

    print(f"Loading {input_path}...")
    signals, signal_headers, header = pyedflib.highlevel.read_edf(input_path)

    # Calculate total duration from the first channel
    fs0 = signal_headers[0]["sample_frequency"]
    duration = len(signals[0]) / fs0

    print(f"Channels : {len(signals)}")
    print(f"Duration : {duration:.2f} seconds ({duration / 60:.2f} minutes)")
    print("-" * 40)

    start_sec = get_float_input(f"Enter start time in seconds (0 - {duration:.2f}): ", 0.0, duration)
    end_sec = get_float_input(f"Enter end time in seconds ({start_sec:.2f} - {duration:.2f}): ", start_sec, duration)

    if end_sec <= start_sec:
        print("Error: End time must be greater than start time.")
        return

    # Slice each channel using its own sampling frequency
    cropped_signals = []
    for sig, sig_hdr in zip(signals, signal_headers):
        fs = sig_hdr["sample_frequency"]
        start_idx = int(round(start_sec * fs))
        end_idx = int(round(end_sec * fs))
        cropped_signals.append(np.ascontiguousarray(sig[start_idx:end_idx]))

    # Preserve annotations shifted to the new start time, if present
    if "annotations" in header and header["annotations"]:
        new_annotations = []
        for onset, dur, desc in header["annotations"]:
            if start_sec <= onset <= end_sec:
                new_annotations.append([onset - start_sec, dur, desc])
        header["annotations"] = new_annotations

    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_cut{ext}"

    print(f"Saving cropped file ({end_sec - start_sec:.2f}s) to {output_path}...")
    pyedflib.highlevel.write_edf(
        output_path,
        cropped_signals,
        signal_headers,
        header,
        file_type=pyedflib.FILETYPE_BDFPLUS,
    )
    print("Done!")


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        in_file = sys.argv[1]
        out_file = sys.argv[2] if len(sys.argv) >= 3 else None
    else:
        in_file = input("Enter path to input .bdf file: ").strip().strip('"').strip("'")
        out_file = None

    cut_bdf(in_file, out_file)