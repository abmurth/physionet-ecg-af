"""R-peak detection, a simplified Pan-Tompkins detector.

The R-peak is the tall spike in each heartbeat. Finding every one gives the
beat times, and the gaps between them (RR intervals) are the single most
useful signal for spotting atrial fibrillation.

Steps (Pan & Tompkins, 1985):
  1. band-pass 5-15 Hz   keeps the QRS spike, drops P/T waves and drift
  2. differentiate       highlights steep slopes
  3. square              makes everything positive, exaggerates big slopes
  4. moving average      merges each QRS into one smooth bump
  5. threshold + peaks   one bump = one beat
  6. refine              step back to the true peak in the filtered signal
"""

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from . import FS


def detect_rpeaks(x, fs=FS):
    """Return the sample index of every R-peak in ECG `x`."""
    sos = butter(2, [5, 15], btype="bandpass", fs=fs, output="sos")
    qrs = sosfiltfilt(sos, x)                                   # step 1
    energy = np.gradient(qrs) ** 2                              # steps 2-3
    win = int(0.12 * fs)                                        # ~ one QRS wide
    bumps = np.convolve(energy, np.ones(win) / win, mode="same")  # step 4

    # Step 5. Threshold = a fraction of the *typical* bump height. "Typical"
    # is the median of the per-2-second maxima, so one huge artefact spike
    # cannot push the threshold above every real beat.
    seg = 2 * fs
    n_seg = max(1, len(bumps) // seg)
    typical = np.median([bumps[i * seg:(i + 1) * seg].max() for i in range(n_seg)])
    # Beats cannot be closer than 250 ms (that would be 240 beats per minute).
    candidates, _ = find_peaks(bumps, height=0.25 * typical, distance=int(0.25 * fs))
    if len(candidates) == 0:
        return candidates

    # Step 6. Electrodes can be worn either way round, so R may point down.
    # Decide the polarity once for the whole recording, then take the extreme
    # point of that polarity within +-80 ms of each candidate.
    r = int(0.08 * fs)
    windows = [qrs[max(0, c - r):c + r + 1] for c in candidates]
    sign = 1.0 if np.median([w.max() for w in windows]) >= np.median([-w.min() for w in windows]) else -1.0
    peaks = [max(0, c - r) + int(np.argmax(sign * w)) for c, w in zip(candidates, windows)]
    return np.unique(peaks)
