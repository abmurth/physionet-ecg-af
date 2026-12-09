"""Synthetic ECG with known ground truth.

Real recordings have no "answer key" for where each beat is. A synthetic one
does, because we place every beat ourselves. That lets tests check the filter
and the R-peak detector against exact truth.

Each beat is a sum of five Gaussian bumps: P, Q, R, S, T.
"""

import numpy as np

from . import FS

# (time offset from the R-peak in s, width in s, height in mV)
WAVES = {
    "P": (-0.20, 0.025, 0.15),
    "Q": (-0.03, 0.010, -0.10),
    "R": (0.00, 0.012, 1.00),
    "S": (0.03, 0.012, -0.20),
    "T": (0.25, 0.045, 0.30),
}


def synth_ecg(duration_s=30.0, fs=FS, hr_bpm=70.0, rhythm="normal",
              noise_mv=0.02, drift_mv=0.0, hum_mv=0.0, seed=0):
    """Return (ecg_in_mV, true_r_peak_samples).

    rhythm="normal": steady beat with ~3% natural variation, P wave present.
    rhythm="af":     irregularly irregular beat, no P wave, small 6 Hz
                     "fibrillatory" ripple instead. These are the three
                     textbook signs of atrial fibrillation.
    drift_mv / hum_mv add 0.3 Hz baseline wander and 60 Hz powerline noise.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    mean_rr = 60.0 / hr_bpm

    beat_times = []
    now = 0.5
    while now < duration_s - 0.5:
        beat_times.append(now)
        if rhythm == "af":
            now += mean_rr * rng.uniform(0.6, 1.4)
        else:
            now += mean_rr * (1 + 0.03 * rng.standard_normal())
    beat_times = np.array(beat_times)

    ecg = np.zeros(n)
    for name, (offset, width, height) in WAVES.items():
        if name == "P" and rhythm == "af":
            continue
        for bt in beat_times:
            ecg += height * np.exp(-0.5 * ((t - bt - offset) / width) ** 2)
    if rhythm == "af":
        ecg += 0.05 * np.sin(2 * np.pi * 6.0 * t + rng.uniform(0, 2 * np.pi))

    ecg += noise_mv * rng.standard_normal(n)
    ecg += drift_mv * np.sin(2 * np.pi * 0.3 * t)
    ecg += hum_mv * np.sin(2 * np.pi * 60.0 * t)
    return ecg, np.round(beat_times * fs).astype(int)
