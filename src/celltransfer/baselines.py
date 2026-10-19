"""Simple baselines fitted on training cells, selected on validation donors."""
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


def features(adata):
    return log_cp10k(adata.X, adata.obs.library.to_numpy())


def probabilities(model, x):
    """Class probabilities in the fixed CLASSES order, zero for classes unseen in fit."""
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
    return make(candidates[best]).fit(x_train, y_train), dict(candidates=candidates, validation_macro_f1=scores,
                                                              selected=candidates[best])


def logistic(C):
    return LogisticRegression(C=C, max_iter=2000, solver='lbfgs')


def run_simple(train, validation, target, *, lr_candidates, k_candidates, n_pcs=50, seed=2026):
    y_train, y_val = train.obs.cell_class.to_numpy(), validation.obs.cell_class.to_numpy()
    scaler = GeneScaler().fit(features(train))
    x_train, x_val, x_target = (scaler.transform(features(a)) for a in (train, validation, target))
    out, info = {}, {}
    majority = max(CLASSES, key=lambda c: (y_train == c).sum())
    out['M0_majority'] = np.tile(np.eye(len(CLASSES))[CLASSES.index(majority)], (target.n_obs, 1))
    info['M0_majority'] = dict(class_=majority)
    model, info['B1_logistic_regression'] = select(logistic, lr_candidates, x_train, y_train, x_val, y_val)
    out['B1_logistic_regression'] = probabilities(model, x_target)
    pca = PCA(n_components=n_pcs, random_state=seed).fit(x_train.toarray())
    p_train, p_val, p_target = (pca.transform(x.toarray()) for x in (x_train, x_val, x_target))
    model, info['B2_knn_pca'] = select(lambda k: KNeighborsClassifier(n_neighbors=k), k_candidates,
                                       p_train, y_train, p_val, y_val)
    out['B2_knn_pca'] = probabilities(model, p_target)
    return out, info


def run_embedding_classifier(e_train, y_train, e_val, y_val, e_target, *, lr_candidates):
    model, info = select(logistic, lr_candidates, e_train, y_train, e_val, y_val)
    return probabilities(model, e_target), info
