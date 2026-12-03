"""Simple baselines fitted on training cells, selected on validation donors.

B1 (logistic regression) and B2 (kNN on 50 PCs) normalize the 3,000 HVG counts
by full-transcriptome library size (``obs['library']``) before ``log1p``,
matching the CP10k denominator used during training-only HVG selection. Pass
``library_col='hvg_library'`` to ``features()`` if normalizing over the 3,000
HVGs alone for comparison with scGPT's HVG-subset ``normalize_total=1e4``.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from .data import CLASSES, log_cp10k
from .metrics import macro_f1


class GeneScaler:
    """Unit-variance scaling without centering (keeps sparsity), clipped at 10."""

    def fit(self, x):
        mean = np.asarray(x.mean(axis=0)).ravel()
        sq = np.asarray(x.multiply(x).mean(axis=0)).ravel()
        std = np.sqrt(np.maximum(sq-mean**2, 0))
        self.scale = np.where(std > 0, 1/std, 0.0)
        return self

    def transform(self, x):
        scaled = x.multiply(self.scale[None, :]).tocsr()
        scaled.data = np.minimum(scaled.data, 10.0)
        return scaled


def features(adata, library_col: str = 'library'):
    """log1p(count / library * 1e4); defaults to full-transcriptome ``obs['library']``."""
    lib = adata.obs[library_col].to_numpy() if library_col in adata.obs else np.asarray(adata.X.sum(axis=1)).ravel()
    return log_cp10k(adata.X, lib)


def probabilities(model, x):
    """Class probabilities in the fixed CLASSES order, zero for classes unseen in fit."""
    if x.shape[0] == 0:
        return np.empty((0, len(CLASSES)), dtype=np.float64)
    p = model.predict_proba(x)
    full = np.zeros((p.shape[0], len(CLASSES)))
    full[:, [CLASSES.index(c) for c in model.classes_]] = p
    return full


def select(make, candidates, x_train, y_train, x_val, y_val):
    scores = []
    for value in candidates:
        model = make(value).fit(x_train, y_train)
        scores.append(macro_f1(y_val, np.asarray(CLASSES)[probabilities(model, x_val).argmax(1)]))
    best = int(np.argmax(scores))
    return make(candidates[best]).fit(x_train, y_train), {
        'candidates': candidates,
        'validation_macro_f1': scores,
        'selected': candidates[best],
    }


def logistic(C):
    return LogisticRegression(C=C, max_iter=2000, solver='lbfgs')


def run_simple(train, validation, target, *, lr_candidates, k_candidates, n_pcs=50, seed=2026, library_col='library'):
    y_train, y_val = train.obs.cell_class.to_numpy(), validation.obs.cell_class.to_numpy()
    scaler = GeneScaler().fit(features(train, library_col=library_col))
    x_train, x_val, x_target = (scaler.transform(features(a, library_col=library_col)) for a in (train, validation, target))
    out, info = {}, {}
    majority = max(CLASSES, key=lambda c: (y_train == c).sum())
    out['M0_majority'] = np.tile(np.eye(len(CLASSES))[CLASSES.index(majority)], (target.n_obs, 1))
    info['M0_majority'] = {'class_': majority}
    model, info['B1_logistic_regression'] = select(logistic, lr_candidates, x_train, y_train, x_val, y_val)
    out['B1_logistic_regression'] = probabilities(model, x_target)
    n_comp = min(n_pcs, x_train.shape[0], x_train.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed).fit(x_train.toarray())
    p_train, p_val, p_target = (pca.transform(x.toarray()) for x in (x_train, x_val, x_target))
    model, info['B2_knn_pca'] = select(lambda k: KNeighborsClassifier(n_neighbors=k), k_candidates,
                                       p_train, y_train, p_val, y_val)
    out['B2_knn_pca'] = probabilities(model, p_target)
    return out, info


def run_embedding_classifier(e_train, y_train, e_val, y_val, e_target, *, lr_candidates):
    model, info = select(logistic, lr_candidates, e_train, y_train, e_val, y_val)
    return probabilities(model, e_target), info
