"""Problem 1: clean a contaminated ECG without moving its peaks.

PROBLEM
-------
A 30 s ECG sampled at 300 Hz is the sum of a clean ECG and two contaminants:
0.3 mV of 0.3 Hz baseline wander and 0.1 mV of 60 Hz powerline hum.

    clean, r = synth_ecg(noise_mv=0, seed=1)
    dirty, _ = synth_ecg(noise_mv=0, seed=1, drift_mv=0.3, hum_mv=0.1)

(a) Design a filter that removes both contaminants. Report the signal-to-noise
    ratio in dB before and after, where noise = signal - clean, ignoring the
    first and last second (filter edge effects) and subtracting each signal's
    mean first (a constant offset carries no information in an ECG).
(b) Apply the same filter causally (one pass, `sosfilt`) and zero-phase (two
    passes, `sosfiltfilt`). For each, report how far the R-peaks move, as the
    median shift in ms between the true R-peak and the nearest local maximum.
(c) Explain the result of (b) and say which version an RR-interval analysis
    should use.

REFERENCE SOLUTION
------------------
A 3rd-order Butterworth band-pass from 0.5 to 40 Hz. 0.3 Hz is below the pass
band and 60 Hz is above it, so one filter handles both.

(c) A causal filter delays each frequency by a different amount, so the output
is both late and distorted. Running the filter a second time backwards applies
the opposite delay, which cancels the first exactly (zero phase). RR analysis
only needs *differences* between beat times, so a constant delay would cancel,
but waveform distortion changes where the peak is and what it looks like, so
zero-phase is the safe choice. Its cost is that it needs the whole recording
up front, so it cannot run in real time.

Expected output: SNR rises from about -3 dB to about +24 dB; the causal
filter moves the peaks by about 7 ms (2 samples); zero-phase moves them 0 ms.
"""

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from ecgaf import FS
from ecgaf.synth import synth_ecg


def snr_db(signal, clean):
    core = slice(FS, -FS)
    signal, clean = signal[core] - signal[core].mean(), clean[core] - clean[core].mean()
    return 10 * np.log10(np.sum(clean ** 2) / np.sum((signal - clean) ** 2))


def peak_shift_ms(signal, true_peaks, search_ms=60):
    r = int(search_ms / 1000 * FS)
    shifts = [np.argmax(signal[p - r:p + r + 1]) - r for p in true_peaks[2:-2]]
    return float(np.median(shifts)) / FS * 1000


def solve():
    clean, r = synth_ecg(noise_mv=0, seed=1)
    dirty, _ = synth_ecg(noise_mv=0, seed=1, drift_mv=0.3, hum_mv=0.1)
    sos = butter(3, [0.5, 40], btype="bandpass", fs=FS, output="sos")
    causal, zero_phase = sosfilt(sos, dirty), sosfiltfilt(sos, dirty)
    return {
        "snr_before_db": snr_db(dirty, clean),
        "snr_after_db": snr_db(zero_phase, clean),
        "causal_shift_ms": peak_shift_ms(causal, r),
        "zero_phase_shift_ms": peak_shift_ms(zero_phase, r),
    }


if __name__ == "__main__":
    for k, v in solve().items():
        print(f"{k:22s} {v:7.2f}")
