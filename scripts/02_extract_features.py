"""Step 2: run every recording through filter -> R-peaks -> features.

Saves one table per setting to results/features_{filtered,raw}.npz so the
experiments in step 3 never have to touch the raw signals again.
"""

from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from ecgaf.data import load_labels, load_record
from ecgaf.features import extract

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

names, labels = load_labels()


def one(name, use_filter):
    return extract(load_record(name), use_filter=use_filter)


for tag, use_filter in [("filtered", True), ("raw", False)]:
    print(f"extracting features ({tag}) from {len(names)} recordings ...")
    rows = Parallel(n_jobs=-1)(delayed(one)(n, use_filter) for n in names)
    feature_names = list(rows[0][0].keys())
    hand = np.array([[f[k] for k in feature_names] for f, _ in rows])
    templates = np.array([t for _, t in rows])
    np.savez(OUT / f"features_{tag}.npz",
             X=np.hstack([hand, templates]), y=np.array(labels),
             names=np.array(names), feature_names=np.array(feature_names))
    print(f"  saved {hand.shape[1]} features + {templates.shape[1]}-sample template per recording")
