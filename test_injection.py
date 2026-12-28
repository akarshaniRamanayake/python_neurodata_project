from artifact_injection import inject_blinks, inject_bad_channel
from simulator import EEGSimulator, generate_synthetic_eeg

clean = generate_synthetic_eeg(duration=30.0)
dirty, blinks = inject_blinks(clean, {"EEG 1": 1.0, "EEG 2": 0.6})
dirty, dead = inject_bad_channel(dirty, "EEG 5", 10, 15, kind="dead")
dirty, noisy = inject_bad_channel(dirty, "EEG 7", 20, 25, kind="noisy")
truth = blinks + dead + noisy

for item in truth:
    print(item)

sim = EEGSimulator(raw=dirty, chunk_duration=0.25)
t, chunk = sim.get_next_chunk()
if chunk is not None:
    print("Chunk shape:", chunk.shape)