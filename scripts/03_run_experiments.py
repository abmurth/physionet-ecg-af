"""Step 3: score every model variant with 5-fold stratified cross-validation.

Each experiment changes ONE thing relative to the full model, so the table
shows what each design decision is worth. Writes results/experiments.json.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ecgaf import CLASSES
from ecgaf.model import build_model
from ecgaf.scoring import challenge_score

OUT = Path(__file__).resolve().parents[1] / "results"
ALL = ("rr", "morph", "spectral", "quality")

# name -> (feature file, build_model keyword arguments)
EXPERIMENTS = {
    "full model":                 ("filtered", dict(groups=ALL, pca_components=8)),
    "no PCA template":            ("filtered", dict(groups=ALL, pca_components=0)),
    "no band-pass filter":        ("raw",      dict(groups=ALL, pca_components=8)),
    "RR features only":           ("filtered", dict(groups=("rr",), pca_components=0)),
    "RR + morphology":            ("filtered", dict(groups=("rr", "morph"), pca_components=0)),
    "PCA template only":          ("filtered", dict(groups=(), pca_components=8)),
    "logistic regression (full)": ("filtered", dict(groups=ALL, pca_components=8, kind="logreg")),
}


def cross_validate(X, y, feature_names, **model_kwargs):
    """Train on 4/5 of the data, predict the held-out 1/5, repeat 5 times.

    Every recording gets predicted exactly once, by a model that never saw it.
    "Stratified" keeps the class mix the same in every fold.
    """
    y_pred = np.empty_like(y)
    fold_scores = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for train, test in folds.split(X, y):
        model = build_model(feature_names, **model_kwargs).fit(X[train], y[train])
        y_pred[test] = model.predict(X[test])
        fold_scores.append(challenge_score(y[test], y_pred[test])[0])
    score, per_class, cm = challenge_score(y, y_pred)
    return {
        "score": score,
        "fold_mean": float(np.mean(fold_scores)),
        "fold_std": float(np.std(fold_scores)),
        "f1": {c: float(per_class[c]) for c in CLASSES},
        "confusion_matrix": cm.tolist(),
    }


results = {}
for name, (tag, kwargs) in EXPERIMENTS.items():
    d = np.load(OUT / f"features_{tag}.npz")
    r = cross_validate(d["X"], d["y"], list(d["feature_names"]), **kwargs)
    results[name] = r
    print(f"{name:28s} score {r['score']:.3f}  (folds {r['fold_mean']:.3f} +- {r['fold_std']:.3f})  "
          + "  ".join(f"{c}={r['f1'][c]:.2f}" for c in CLASSES))

(OUT / "experiments.json").write_text(json.dumps(results, indent=2))
