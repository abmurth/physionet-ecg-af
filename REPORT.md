# Technical report: AF classification from single-lead ECG

## 1. Task

The PhysioNet/CinC Challenge 2017 asks for a classifier that labels a short ECG from a handheld device as **Normal**, **AF** (atrial fibrillation), **Other** rhythm, or **Noisy**. AF is the most common sustained heart arrhythmia and a major cause of stroke, and it often comes and goes, so cheap screening from a 30-second recording is clinically useful.

## 2. Data

8,528 recordings from the public training set, one lead, 300 Hz, 9 to 61 seconds long. Labels are the final corrected version (`REFERENCE-v3.csv`).

| Class | Count | Share |
|---|---|---|
| Normal | 5,076 | 59.5% |
| Other | 2,415 | 28.3% |
| AF | 758 | 8.9% |
| Noisy | 279 | 3.3% |

The classes are heavily imbalanced, which drives two decisions below: the metric and the class weighting.

## 3. Method

**Filtering.** Third-order Butterworth band-pass, 0.5–40 Hz, applied forwards and backwards so it adds no time delay. This removes baseline wander, powerline hum and most muscle noise.

**Beat detection.** A simplified Pan-Tompkins detector written from scratch: band-pass 5–15 Hz, differentiate, square, 120 ms moving average, then peak-picking. Two changes from the textbook version make it robust on this data:

- The threshold is 25% of the *median* of per-2-second maxima, so a single large artefact cannot raise the threshold above the real beats.
- Polarity is decided once per recording, because some recordings were taken with the device held the other way round and have downward R-peaks.

**Segmentation.** Each beat is cut out from 250 ms before to 400 ms after its R-peak. The median across all beats gives one noise-resistant template per recording.

**Features (28 hand-designed).**

| Group | Count | Examples | What it captures |
|---|---|---|---|
| RR | 11 | RMSSD, pNN50, coefficient of variation, sample entropy, Poincaré SD1/SD2 | Irregular beat timing, the main sign of AF |
| Morphology | 6 | P-wave range, QRS width, beat-to-template correlation | Missing P wave in AF; abnormal beat shapes |
| Spectral | 5 | Power share in 4–9 Hz, spectral entropy | Fibrillatory ripple; noise |
| Quality | 6 | Kurtosis, flat-line share, beats per second | Whether the recording is usable |

**Learned representation.** The 195-sample template is scaled to unit height and compressed to 8 numbers with PCA. PCA is fitted inside the model pipeline, so during cross-validation it only ever sees training folds.

**Classifier.** Histogram gradient-boosted trees (scikit-learn), 300 iterations, learning rate 0.08, balanced class weights. Hyperparameters were set once and not tuned.

## 4. Validation

- **Metric.** The official challenge score: mean F1 over Normal, AF and Other. Accuracy would be misleading here, since always answering "Normal" scores 59.5%.
- **Protocol.** 5-fold stratified cross-validation with a fixed seed. Every recording is predicted exactly once by a model that did not train on it. Reported as the pooled score plus the standard deviation across folds.
- **No leakage.** Every per-recording step (filter, detector, features) uses only that recording. The one step that learns across recordings, PCA, is refitted per fold.
- **Component tests.** The filter and detector are checked against synthetic ECGs where beat positions are known exactly, including inverted polarity, baseline drift, powerline hum and a spike artefact 20 times taller than a beat.
- **Ablations.** Each experiment changes one thing relative to the full model.

## 5. Results

| Experiment | Score | Fold SD | F1 Normal | F1 AF | F1 Other | F1 Noisy |
|---|---|---|---|---|---|---|
| **Full model** | **0.816** | 0.008 | 0.90 | 0.81 | 0.74 | 0.67 |
| No PCA template | 0.812 | 0.004 | 0.90 | 0.81 | 0.73 | 0.70 |
| No band-pass filter | 0.808 | 0.011 | 0.90 | 0.80 | 0.73 | 0.67 |
| RR + morphology features | 0.809 | 0.009 | 0.89 | 0.81 | 0.73 | 0.62 |
| RR features only | 0.765 | 0.006 | 0.87 | 0.76 | 0.67 | 0.52 |
| Logistic regression, all features | 0.740 | 0.011 | 0.85 | 0.72 | 0.65 | 0.52 |
| PCA template only | 0.530 | 0.009 | 0.75 | 0.40 | 0.44 | 0.19 |

![Ablation chart](results/ablation.png)

**What the ablations show.**

- RR features alone reach 0.765. Rhythm irregularity carries most of the information.
- Adding six morphology features gives the largest single gain (+0.044).
- Spectral and quality features add a further 0.003 to the challenge score, which is noise-level, but lift Noisy-class F1 from 0.62 to 0.70.
- Trees beat a linear model by 0.076 on identical features, so the classes are not linearly separable in this feature space.
- Removing the band-pass filter costs 0.008 and removing PCA costs 0.004. Both are within one fold standard deviation, so **neither effect is established by this experiment**. The filter result is less surprising than it looks: the detector has its own internal 5–15 Hz filter, and the median template already suppresses noise.
- The PCA template alone scores 0.530. An average beat shape contains no timing information, so it cannot see irregularity.

**Where the full model fails.** From the confusion matrix (rows are true class):

| | → Normal | → AF | → Other | → Noisy |
|---|---|---|---|---|
| Normal | 4,679 | 20 | 353 | 24 |
| AF | 26 | 603 | 117 | 12 |
| Other | 569 | 95 | 1,715 | 36 |
| Noisy | 49 | 13 | 39 | 178 |

- 80% of AF recordings are caught. Missed AF mostly goes to Other (117), rarely to Normal (26).
- The dominant error is Normal ↔ Other (922 recordings). "Other" is a catch-all for many different rhythms, some of which differ from normal only in a few beats.

## 6. Limitations

- **Not the official test set.** The top 2017 entries scored 0.83 on a hidden test set that was never released. This 0.816 is a cross-validated estimate on training data and the two should not be compared directly.
- **Untuned.** No hyperparameter search was run. That keeps the estimate honest (nothing was fitted to the validation folds) but probably leaves performance unclaimed.
- **Summary features discard detail.** One median template per recording cannot represent occasional abnormal beats, which is likely part of the Normal ↔ Other confusion. Per-beat features or a 1-D convolutional network on the raw signal are the obvious next steps.
- **Label noise.** The challenge organisers relabelled the data twice; some disagreement between experts remains and caps achievable scores.
- **One device, one population.** Nothing here shows the model transfers to other hardware.

## 7. References

1. Clifford GD, Liu C, Moody B, et al. AF Classification from a Short Single Lead ECG Recording: the PhysioNet/Computing in Cardiology Challenge 2017. *Computing in Cardiology* 2017;44.
2. Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 2000;101(23):e215–e220.
3. Pan J, Tompkins WJ. A Real-Time QRS Detection Algorithm. *IEEE Trans Biomed Eng* 1985;32(3):230–236.
4. Richman JS, Moorman JR. Physiological time-series analysis using approximate entropy and sample entropy. *Am J Physiol Heart Circ Physiol* 2000;278(6):H2039–H2049.
