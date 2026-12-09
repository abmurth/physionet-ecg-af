"""The official PhysioNet/CinC Challenge 2017 score.

For each class c, with C the confusion matrix (rows = truth, columns = guess):

    F1_c = 2 * C[c, c] / (row_sum_c + column_sum_c)

The challenge score is the average of F1 for Normal, AF and Other. The Noisy
class is predicted but not averaged in.
"""

import numpy as np
from sklearn.metrics import confusion_matrix

from . import CLASSES


def challenge_score(y_true, y_pred):
    """Return (score, {class: F1}, confusion_matrix)."""
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    totals = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = 2 * np.diag(cm) / np.maximum(totals, 1)
    per_class = dict(zip(CLASSES, f1))
    return float(np.mean(f1[:3])), per_class, cm
