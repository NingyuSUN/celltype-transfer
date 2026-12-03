"""Macro F1 over the fixed eight classes and a paired donor bootstrap."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from .data import CLASSES


def macro_f1(y_true, y_pred):
    """Mean F1 over classes present in y_true (a class absent from truth is not scored)."""
    present = [c for c in CLASSES if (np.asarray(y_true) == c).any()]
    return float(f1_score(y_true, y_pred, labels=present, average='macro', zero_division=0))


def summary(y_true, y_pred):
    present = [c for c in CLASSES if (np.asarray(y_true) == c).any()]
    per_class = f1_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    return {
        'n_cells': len(y_true),
        'macro_f1': macro_f1(y_true, y_pred),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'accuracy': float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        'per_class_f1': dict(zip(present, map(float, per_class), strict=True)),
        'classes_scored': present,
    }


def donor_bootstrap(y_true, pred_a, pred_b, donors, *, draws=2000, seed=2026):
    """Paired macro-F1 difference (a - b); resample donors, keep all their cells."""
    donors = np.asarray(donors)
    unique = sorted(set(donors))
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([np.flatnonzero(donors == d) for d in chosen])
        estimates.append(macro_f1(y_true[index], pred_a[index])-macro_f1(y_true[index], pred_b[index]))
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {
        'point_estimate': macro_f1(y_true, pred_a)-macro_f1(y_true, pred_b),
        'ci_lower': float(lower),
        'ci_upper': float(upper),
        'n_donors': len(unique),
        'draws': draws,
        'seed': seed,
        'positive_favors': 'first method',
    }
