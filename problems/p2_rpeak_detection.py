"""Problem 2: detect heartbeats and score the detector properly.

PROBLEM
-------
Generate ten 30 s ECGs (seeds 0-9, 300 Hz, 75 bpm) at each noise level
sigma in {0.02, 0.1, 0.2, 0.4} mV of white noise:

    ecg, true_r = synth_ecg(hr_bpm=75, noise_mv=sigma, seed=seed)

(a) Implement an R-peak detector. It may not use `true_r`.
(b) Score it. A detection is a true positive if it lies within 50 ms of a true
    beat that has not already been matched. Report, per noise level,
        sensitivity = TP / (TP + FN)   "what share of real beats did I find?"
        PPV         = TP / (TP + FP)   "what share of my detections are real?"
(c) Why are both numbers needed? Describe a useless detector that scores 100%
    on each one alone.

REFERENCE SOLUTION
------------------
(a) The simplified Pan-Tompkins detector in `ecgaf/rpeaks.py`: band-pass
5-15 Hz, differentiate, square, moving average, threshold, refine.

(c) A detector that marks every sample as a beat finds every real beat
(sensitivity 100%) but nearly all its detections are false (PPV near 0). A
detector that marks only the single most obvious beat is always right (PPV
100%) but misses the rest (sensitivity near 0). Only the pair shows quality.

Expected output: sensitivity and PPV of 100% up to sigma = 0.2 mV. At 0.4 mV
(noise is 40% of the R-wave height) sensitivity holds at 99% but PPV drops to
84%: the detector still finds the real beats, and starts inventing extra ones.
Reporting sensitivity alone would hide that failure.
"""

import numpy as np

from ecgaf import FS
from ecgaf.rpeaks import detect_rpeaks
from ecgaf.synth import synth_ecg


def match(detected, truth, tol_ms=50):
    """Greedy one-to-one matching. Returns (TP, FP, FN)."""
    tol = tol_ms / 1000 * FS
    unmatched = list(truth)
    tp = 0
    for d in detected:
        if unmatched:
            nearest = min(unmatched, key=lambda t: abs(t - d))
            if abs(nearest - d) <= tol:
                unmatched.remove(nearest)
                tp += 1
    return tp, len(detected) - tp, len(unmatched)


def solve():
    out = {}
    for sigma in [0.02, 0.1, 0.2, 0.4]:
        tp = fp = fn = 0
        for seed in range(10):
            ecg, true_r = synth_ecg(hr_bpm=75, noise_mv=sigma, seed=seed)
            a, b, c = match(detect_rpeaks(ecg), true_r)
            tp, fp, fn = tp + a, fp + b, fn + c
        out[sigma] = {"sensitivity": tp / (tp + fn), "ppv": tp / (tp + fp)}
    return out


if __name__ == "__main__":
    for sigma, r in solve().items():
        print(f"noise {sigma:4.2f} mV   sensitivity {r['sensitivity']:.3f}   PPV {r['ppv']:.3f}")
