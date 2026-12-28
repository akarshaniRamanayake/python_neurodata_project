def filter_raw(raw, l_freq=1.0, h_freq=40.0):
    """Applies bandpass filtering to an MNE Raw object."""
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
    return raw     