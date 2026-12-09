# physionet-ecg-af

Detecting atrial fibrillation (AF) from short single-lead ECG recordings, using the data and official scoring of the [PhysioNet/Computing in Cardiology Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/).

The whole pipeline is about 400 lines of Python: band-pass filter, a from-scratch R-peak detector, 28 hand-designed features plus a PCA beat embedding, and a gradient-boosted classifier.

**Result: challenge score 0.816 ± 0.008** (5-fold stratified cross-validation on the 8,528 public training recordings).

> This is an independent after-the-fact study, not an official challenge entry. The score is cross-validated on the public training set. The challenge's hidden test set, on which the top 2017 entries scored 0.83, is not public, so the two numbers are not directly comparable.

![A normal and an AF recording with detected beats](results/example_recordings.png)

## What is in here

| Path | What it does |
|---|---|
| `src/ecgaf/preprocess.py` | Zero-phase 0.5–40 Hz band-pass filter |
| `src/ecgaf/rpeaks.py` | Simplified Pan-Tompkins heartbeat detector |
| `src/ecgaf/features.py` | Segments beats and computes rhythm, shape, spectral and quality features |
| `src/ecgaf/model.py` | PCA beat embedding + gradient-boosted trees, in one leak-free pipeline |
| `src/ecgaf/scoring.py` | Official challenge metric |
| `src/ecgaf/synth.py` | Synthetic ECG generator with known beat positions |
| `scripts/01–04` | Download, extract features, run experiments, draw figures |
| `problems/` | Three self-contained signal-processing problems with reference solutions |
| `tests/` | 12 tests against synthetic ground truth |
| [`REPORT.md`](REPORT.md) | Technical report: method, validation, results, limitations |

## Results

| Experiment | Score | Fold SD | F1 Normal | F1 AF | F1 Other | F1 Noisy |
|---|---|---|---|---|---|---|
| **Full model** | **0.816** | 0.008 | 0.90 | 0.81 | 0.74 | 0.67 |
| No PCA template | 0.812 | 0.004 | 0.90 | 0.81 | 0.73 | 0.70 |
| No band-pass filter | 0.808 | 0.011 | 0.90 | 0.80 | 0.73 | 0.67 |
| RR + morphology features | 0.809 | 0.009 | 0.89 | 0.81 | 0.73 | 0.62 |
| RR features only | 0.765 | 0.006 | 0.87 | 0.76 | 0.67 | 0.52 |
| Logistic regression, all features | 0.740 | 0.011 | 0.85 | 0.72 | 0.65 | 0.52 |
| PCA template only | 0.530 | 0.009 | 0.75 | 0.40 | 0.44 | 0.19 |

Score is the mean F1 of Normal, AF and Other, as in the challenge. Three things stand out:

- **Beat timing does most of the work.** Eleven RR-interval statistics alone reach 0.765.
- **Beat shape adds about 0.04.** Six morphology features lift the score to 0.809.
- **The filter and the PCA embedding each add less than 0.01**, which is inside the fold-to-fold spread. This data does not show that either one helps.

![Confusion matrix](results/confusion_matrix.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                 # 12 tests, 2 seconds, no data needed
python problems/p1_filtering.py        # likewise p2, p3

python scripts/01_download.py          # 99 MB from physionet.org
python scripts/02_extract_features.py  # under a minute on a laptop
python scripts/03_run_experiments.py   # about 3 minutes
python scripts/04_make_figures.py
```

All random seeds are fixed, so the table above reproduces exactly.

## Data and references

- Clifford GD, et al. *AF Classification from a Short Single Lead ECG Recording: the PhysioNet/Computing in Cardiology Challenge 2017.* Computing in Cardiology, 2017.
- Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation, 2000.
- Pan J, Tompkins WJ. *A Real-Time QRS Detection Algorithm.* IEEE Trans. Biomed. Eng., 1985.

The data is not redistributed here; `scripts/01_download.py` fetches it from PhysioNet.
