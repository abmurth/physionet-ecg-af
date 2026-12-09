"""Turn one ECG recording into a row of numbers a classifier can use.

Four hand-designed feature groups, each answering one question:

  rr        Is the beat timing regular?          (AF = irregular)
  morph     What does an average beat look like? (AF = no P wave)
  spectral  Where is the signal's energy?        (AF = 4-9 Hz ripple)
  quality   Is this recording usable at all?     (noisy class)

Plus the average beat itself (the "template"), which model.py compresses with
PCA so the classifier can also learn shape features nobody designed by hand.
"""

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from . import FS
from .preprocess import bandpass
from .rpeaks import detect_rpeaks

PRE, POST = int(0.25 * FS), int(0.40 * FS)  # beat window: 250 ms before R, 400 ms after
TEMPLATE_LEN = PRE + POST


def sample_entropy(x, m=1, r_frac=0.2):
    """How unpredictable is a sequence? Higher = more irregular.

    Count pairs of length-m snippets that match (within tolerance r), then see
    how many still match when extended to length m+1. If matches rarely
    survive the extension, the sequence is unpredictable.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < m + 3 or x.std() == 0:
        return np.nan
    r = r_frac * x.std()

    def count_matches(length):
        # Use the same number of snippets for both lengths, as the definition requires.
        snippets = np.array([x[i:i + length] for i in range(len(x) - m)])
        dist = np.abs(snippets[:, None, :] - snippets[None, :, :]).max(axis=2)
        return (dist <= r).sum() - len(snippets)  # drop self-matches

    b, a = count_matches(m), count_matches(m + 1)
    return -np.log(a / b) if a > 0 and b > 0 else np.nan


def rr_features(peaks, fs=FS):
    """Heart-rate-variability statistics from the R-peak times."""
    names = ["rr_mean", "rr_std", "rr_cv", "rr_rmssd", "rr_pnn50", "rr_mad",
             "rr_min", "rr_max", "rr_sd1_sd2", "rr_sampen", "rr_drr_cv"]
    rr = np.diff(peaks) / fs  # seconds between consecutive beats
    if len(rr) < 4:
        return dict.fromkeys(names, np.nan)
    drr = np.diff(rr)         # beat-to-beat change
    sd1 = np.sqrt(0.5) * drr.std()                               # short-term spread
    sd2 = np.sqrt(max(2 * rr.var() - 0.5 * drr.var(), 1e-12))    # long-term spread
    return {
        "rr_mean": rr.mean(),
        "rr_std": rr.std(),
        "rr_cv": rr.std() / rr.mean(),
        "rr_rmssd": np.sqrt(np.mean(drr ** 2)),
        "rr_pnn50": np.mean(np.abs(drr) > 0.05),  # share of changes over 50 ms
        "rr_mad": np.median(np.abs(rr - np.median(rr))),
        "rr_min": rr.min(),
        "rr_max": rr.max(),
        "rr_sd1_sd2": sd1 / sd2,                  # Poincare plot shape
        "rr_sampen": sample_entropy(rr),
        "rr_drr_cv": drr.std() / rr.mean(),
    }


def beat_template(x, peaks):
    """Cut out every beat, line them up on the R-peak, take the median.

    The median keeps what all beats share and throws away noise and the odd
    abnormal beat. Returns (template, beats); template is zeros if no beats.
    """
    beats = np.array([x[p - PRE:p + POST] for p in peaks if p - PRE >= 0 and p + POST <= len(x)])
    if len(beats) < 2:
        return np.zeros(TEMPLATE_LEN), beats
    return np.median(beats, axis=0), beats


def morph_features(template, beats, fs=FS):
    """Shape measurements taken from the average beat."""
    names = ["m_r_amp", "m_p_range", "m_t_amp", "m_qrs_width", "m_beat_corr", "m_beat_corr_min"]
    r_amp = abs(template[PRE])
    if len(beats) < 2 or r_amp == 0:
        return dict.fromkeys(names, np.nan)
    p_zone = template[: PRE - int(0.08 * fs)]   # 250 to 80 ms before R: where P lives
    t_zone = template[PRE + int(0.10 * fs):]    # 100 to 400 ms after R: where T lives
    # QRS width = how long the spike stays above half its height.
    qrs_zone = np.abs(template[PRE - int(0.08 * fs): PRE + int(0.08 * fs)])
    # How alike are the individual beats? Low = noisy or changing beat shapes.
    corr = [np.corrcoef(b, template)[0, 1] for b in beats if b.std() > 0]
    return {
        "m_r_amp": r_amp,
        "m_p_range": (p_zone.max() - p_zone.min()) / r_amp,
        "m_t_amp": np.abs(t_zone).max() / r_amp,
        "m_qrs_width": np.sum(qrs_zone > 0.5 * r_amp) / fs,
        "m_beat_corr": np.mean(corr) if corr else np.nan,
        "m_beat_corr_min": np.min(corr) if corr else np.nan,
    }


def spectral_features(x, fs=FS):
    """Share of signal power in four frequency bands, plus spectral entropy."""
    f, p = welch(x, fs=fs, nperseg=min(len(x), 4 * fs))
    keep = (f >= 0.5) & (f <= 40)
    f, p = f[keep], p[keep]
    p = p / max(p.sum(), 1e-30)  # guard against an all-zero recording
    bands = {"s_0p5_4": (0.5, 4), "s_4_9": (4, 9), "s_9_20": (9, 20), "s_20_40": (20, 40)}
    out = {k: p[(f >= lo) & (f < hi)].sum() for k, (lo, hi) in bands.items()}
    out["s_entropy"] = -np.sum(p * np.log(p + 1e-12))
    return out


def quality_features(x, peaks, fs=FS):
    """Cheap signs that a recording is clean or a mess."""
    return {
        "q_duration": len(x) / fs,
        "q_beats_per_s": len(peaks) / (len(x) / fs),
        "q_std": x.std(),
        "q_kurtosis": kurtosis(x),  # clean ECG is very "spiky" = high kurtosis
        "q_skew": skew(x),
        "q_flat": np.mean(np.abs(np.diff(x)) < 1e-4),  # share of flat-line samples
    }


def extract(x, fs=FS, use_filter=True):
    """Full recipe for one recording. Returns (feature_dict, template)."""
    if use_filter:
        x = bandpass(x, fs=fs)
    peaks = detect_rpeaks(x, fs)
    template, beats = beat_template(x, peaks)
    feats = {}
    feats.update(rr_features(peaks, fs))
    feats.update(morph_features(template, beats, fs))
    feats.update(spectral_features(x, fs))
    feats.update(quality_features(x, peaks, fs))
    # Scale the template to unit height so PCA sees shape, not electrode gain.
    scale = np.abs(template).max()
    return feats, template / scale if scale > 0 else template
