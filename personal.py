"""One model per person, trained and tested on that person's own trials."""
import json
from pathlib import Path

import numpy as np
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import erp, load_game, spectral, zscore_within

XDAWN_CHANS = ["Fz", "F3", "F4", "FC1", "FC2", "C3", "Cz", "C4",
               "CP1", "CP2", "P3", "Pz", "P4", "PO3", "O1", "O2"]


def baseline():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))


def lda():
    # ~1,500 features and ~240 trials, so plain LDA would overfit. shrinkage fixes that
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def xdawn():
    return make_pipeline(XdawnCovariances(4, estimator="oas"), TangentSpace(),
                         LogisticRegression(C=1, max_iter=3000))


def cv_scores(make_model, X, y):
    """Score every trial with a model that never saw it (5-fold)."""
    out = np.zeros(len(y))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        out[test] = make_model().fit(X[train], y[train]).decision_function(X[test])
    return out


def z(s):
    return (s - s.mean()) / s.std()


if __name__ == "__main__":
    X, y, who, chans = load_game()
    spec = zscore_within(spectral(X, chans), who)
    waves = X[:, [chans.index(c) for c in XDAWN_CHANS], :150]
    people = np.unique(who)

    auc = {"baseline": [], "lda": [], "ensemble": []}
    pred = np.zeros_like(y)
    for p in people:
        m = who == p
        s_base = cv_scores(baseline, spec[m], y[m])
        s_lda = cv_scores(lda, np.hstack([erp(X[m]), spec[m]]), y[m])
        try:
            s_ens = z(s_lda) + z(cv_scores(xdawn, waves[m], y[m]))
        except np.linalg.LinAlgError:
            print(p, "xdawn failed, using LDA only")
            s_ens = z(s_lda)
        pred[m] = s_ens > 0
        for name, s in zip(auc, [s_base, s_lda, s_ens]):
            auc[name].append(roc_auc_score(y[m], s))
        print(p, *(f"{name} {auc[name][-1]:.2f}" for name in auc), flush=True)

    auc = {k: np.array(v) for k, v in auc.items()}
    for name, a in auc.items():
        pval = wilcoxon(a - 0.5, alternative="greater").pvalue
        print(f"{name:9s} mean AUC {a.mean():.3f}   above chance {(a > 0.5).sum()}/{len(a)}   p = {pval:.1g}")
    print("ensemble accuracy", round((pred == y).mean(), 4), "on", len(y), "trials")
    print(confusion_matrix(y, pred))

    Path("results").mkdir(exist_ok=True)
    json.dump({"people": people.tolist(), "accuracy": float((pred == y).mean()),
               "confusion": confusion_matrix(y, pred).tolist(),
               **{k: v.round(4).tolist() for k, v in auc.items()}}, open("results/personal.json", "w"))
