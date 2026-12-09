"""Problem 3: detect atrial fibrillation from beat timing alone.

PROBLEM
-------
Generate 200 thirty-second ECGs: seeds 0-99 with rhythm="normal" and seeds
100-199 with rhythm="af". Draw each heart rate from that recording's own seed:

    hr = np.random.default_rng(seed).uniform(55, 110)
    ecg, _ = synth_ecg(hr_bpm=hr, rhythm=rhythm, noise_mv=0.05, seed=seed)

(a) Using only detected R-peak times, compute for each recording
        SDNN  = standard deviation of the RR intervals
        RMSSD = root-mean-square of successive RR differences
        CV    = SDNN / mean RR
(b) Report the AUROC of each of the three as a one-number AF detector.
(c) A patient's heart rate rises steadily from 60 to 100 bpm during a 30 s
    recording, in perfectly normal rhythm (seed 0, no random variation).
    Compute SDNN and RMSSD. Which one wrongly looks like AF, and why?

REFERENCE SOLUTION
------------------
(c) SDNN measures spread around the mean, so a smooth trend inflates it: the
RR intervals differ a lot from their average even though each beat is almost
identical to the one before. RMSSD only compares neighbours, so a slow trend
barely registers. AF is *beat-to-beat* chaos, which is what RMSSD measures.
This is why the main project feeds the classifier several complementary RR
statistics instead of a single one.

Expected output: all three AUROCs are 1.0 on this easy synthetic data (real
data is far harder, see REPORT.md). In (c), SDNN is about 0.11 s, as large as
a typical AF recording here, while RMSSD stays near 0.01 s.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from ecgaf import FS
from ecgaf.rpeaks import detect_rpeaks
from ecgaf.synth import synth_ecg


def rr_stats(rr):
    return {"sdnn": rr.std(), "rmssd": np.sqrt(np.mean(np.diff(rr) ** 2)), "cv": rr.std() / rr.mean()}


def solve():
    stats, is_af = [], []
    for seed in range(200):
        rhythm = "af" if seed >= 100 else "normal"
        hr = np.random.default_rng(seed).uniform(55, 110)
        ecg, _ = synth_ecg(hr_bpm=hr, rhythm=rhythm, noise_mv=0.05, seed=seed)
        stats.append(rr_stats(np.diff(detect_rpeaks(ecg)) / FS))
        is_af.append(rhythm == "af")
    auroc = {k: roc_auc_score(is_af, [s[k] for s in stats]) for k in ["sdnn", "rmssd", "cv"]}

    # (c) a smooth speed-up from 60 to 100 bpm: RR shrinks from 1.0 s to 0.6 s.
    beat_times = [0.0]
    while beat_times[-1] < 30:
        hr_now = 60 + 40 * beat_times[-1] / 30
        beat_times.append(beat_times[-1] + 60 / hr_now)
    trend = rr_stats(np.diff(beat_times))
    return {"auroc": auroc, "trend_sdnn": trend["sdnn"], "trend_rmssd": trend["rmssd"]}


if __name__ == "__main__":
    r = solve()
    for k, v in r["auroc"].items():
        print(f"AUROC {k:6s} {v:.3f}")
    print(f"accelerating normal rhythm: SDNN {r['trend_sdnn']:.3f} s   RMSSD {r['trend_rmssd']:.3f} s")
