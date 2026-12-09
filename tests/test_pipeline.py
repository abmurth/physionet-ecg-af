"""Tests on synthetic ECGs, where the right answer is known exactly."""

import sys
from pathlib import Path

import numpy as np

from ecgaf import FS
from ecgaf.features import TEMPLATE_LEN, extract, sample_entropy
from ecgaf.model import build_model
from ecgaf.preprocess import bandpass
from ecgaf.rpeaks import detect_rpeaks
from ecgaf.scoring import challenge_score
from ecgaf.synth import synth_ecg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "problems"))


def test_bandpass_removes_drift_and_hum():
    clean, _ = synth_ecg(noise_mv=0)
    dirty, _ = synth_ecg(noise_mv=0, drift_mv=0.5, hum_mv=0.2)
    core = slice(FS, -FS)
    error_before = np.std((dirty - clean)[core])
    error_after = np.std((bandpass(dirty) - bandpass(clean))[core])
    assert error_after < 0.05 * error_before


def test_bandpass_does_not_move_peaks():
    x, true_r = synth_ecg(noise_mv=0)
    y = bandpass(x)
    for p in true_r[1:-1]:
        assert abs(np.argmax(y[p - 15:p + 16]) - 15) <= 1


def test_rpeaks_found_exactly():
    for rhythm in ["normal", "af"]:
        x, true_r = synth_ecg(rhythm=rhythm, drift_mv=0.3, hum_mv=0.1)
        found = detect_rpeaks(x)
        assert len(found) == len(true_r)
        assert np.abs(found - true_r).max() <= 2  # within 2 samples (7 ms)


def test_rpeaks_handle_upside_down_ecg():
    x, true_r = synth_ecg()
    found = detect_rpeaks(-x)
    assert len(found) == len(true_r)
    assert np.abs(found - true_r).max() <= 2


def test_rpeaks_survive_one_huge_artefact():
    x, true_r = synth_ecg()
    x[3000:3010] += 20.0  # a spike 20x taller than any heartbeat
    assert abs(len(detect_rpeaks(x)) - len(true_r)) <= 2


def test_rpeaks_on_flat_line():
    assert len(detect_rpeaks(np.zeros(3000))) == 0


def test_af_features_point_the_right_way():
    normal, _ = extract(synth_ecg(rhythm="normal")[0])
    af, _ = extract(synth_ecg(rhythm="af")[0])
    assert af["rr_rmssd"] > 5 * normal["rr_rmssd"]    # irregular timing
    assert af["m_p_range"] < 0.5 * normal["m_p_range"]  # missing P wave


def test_sample_entropy_orders_regular_below_random():
    rng = np.random.default_rng(0)
    regular = np.sin(np.arange(200) * 0.3)
    assert sample_entropy(regular) < sample_entropy(rng.standard_normal(200))


def test_extract_survives_garbage_input():
    feats, template = extract(np.zeros(3000))
    assert template.shape == (TEMPLATE_LEN,)
    assert np.isnan(feats["rr_mean"])


def test_challenge_score_matches_hand_calculation():
    y_true = ["N", "N", "N", "A", "A", "O", "O", "~"]
    y_pred = ["N", "N", "O", "A", "N", "O", "O", "~"]
    score, f1, _ = challenge_score(y_true, y_pred)
    # N: 2 correct, 3 true, 3 predicted -> 2*2/(3+3). A: 2*1/(2+1). O: 2*2/(2+3).
    assert np.isclose(f1["N"], 4 / 6) and np.isclose(f1["A"], 2 / 3) and np.isclose(f1["O"], 4 / 5)
    assert np.isclose(score, (4 / 6 + 2 / 3 + 4 / 5) / 3)  # noisy class not averaged in


def test_model_separates_synthetic_normal_from_af():
    rows, labels = [], []
    for seed in range(160):
        rhythm = "af" if seed % 2 else "normal"
        feats, template = extract(synth_ecg(duration_s=15, rhythm=rhythm, seed=seed)[0])
        rows.append(list(feats.values()) + list(template))
        labels.append("A" if rhythm == "af" else "N")
    X, y = np.array(rows), np.array(labels)
    for kind in ["gbm", "logreg"]:
        model = build_model(list(feats.keys()), kind=kind).fit(X[:120], y[:120])
        assert (model.predict(X[120:]) == y[120:]).all()


def test_problem_reference_solutions():
    import p1_filtering, p2_rpeak_detection, p3_af_from_rr

    r1 = p1_filtering.solve()
    assert r1["snr_before_db"] < 0 and r1["snr_after_db"] > 20
    assert r1["zero_phase_shift_ms"] == 0 and r1["causal_shift_ms"] > 3

    r2 = p2_rpeak_detection.solve()
    assert r2[0.2] == {"sensitivity": 1.0, "ppv": 1.0}
    assert r2[0.4]["sensitivity"] > 0.95 and r2[0.4]["ppv"] < r2[0.4]["sensitivity"]

    r3 = p3_af_from_rr.solve()
    assert r3["auroc"]["rmssd"] > 0.99
    assert r3["trend_sdnn"] > 5 * r3["trend_rmssd"]
