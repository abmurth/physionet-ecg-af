"""Download and load the PhysioNet/CinC Challenge 2017 training set.

8,528 single-lead ECG recordings from a handheld AliveCor device, 9-61 s long,
sampled at 300 Hz. Each has one label: N (normal), A (atrial fibrillation),
O (other rhythm) or ~ (too noisy).
"""

import csv
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat

BASE_URL = "https://physionet.org/files/challenge-2017/1.0.0/"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def download(data_dir=DATA_DIR):
    """Fetch the recordings (99 MB zip) and the final (v3) labels."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ["training2017.zip", "REFERENCE-v3.csv"]:
        target = data_dir / name
        if not target.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(BASE_URL + name, target)
    if not (data_dir / "training2017").exists():
        with zipfile.ZipFile(data_dir / "training2017.zip") as z:
            z.extractall(data_dir)


def load_labels(data_dir=DATA_DIR):
    """Return (record_names, labels) as two lists, in file order."""
    with open(data_dir / "REFERENCE-v3.csv") as f:
        rows = list(csv.reader(f))
    return [r[0] for r in rows], [r[1] for r in rows]


def load_record(name, data_dir=DATA_DIR):
    """Return one recording as a float array in millivolts."""
    raw = loadmat(data_dir / "training2017" / f"{name}.mat")["val"][0]
    return raw.astype(np.float64) / 1000.0  # stored as integer microvolts
