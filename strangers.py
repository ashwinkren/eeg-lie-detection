"""Does a model trained on some people work on people it has never seen? (no)"""
import json

import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import load_crime, load_game, spectral, zscore_within

MODELS = [
    {"clf": [LogisticRegression(max_iter=3000)], "clf__C": [0.01, 0.1, 1]},
    {"clf": [SVC()], "clf__C": [0.1, 1, 10]},
    {"clf": [RandomForestClassifier(300, min_samples_leaf=5, random_state=42)], "clf__max_depth": [5, None]},
]


def pipe(clf=None):
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def report(name, y, pred, score):
    hits = int((pred == y).sum())
    p = binomtest(hits, len(y), 0.5, alternative="greater").pvalue
    print(f"{name:22s} accuracy {hits / len(y):.3f}   AUC {roc_auc_score(y, score):.2f}   p = {p:.2g}", flush=True)
    return {"accuracy": hits / len(y), "auc": roc_auc_score(y, score), "p": p, "trials": len(y)}


def score_of(model, X):
    return model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)[:, 1]


def new_people(name, X, y, groups):
    # hold out 25% of the people, pick and tune the model on the rest, test once
    train, test = next(GroupShuffleSplit(1, test_size=0.25, random_state=42).split(X, y, groups))
    search = GridSearchCV(pipe(), MODELS, cv=GroupKFold(4), scoring="roc_auc", n_jobs=-1)
    model = search.fit(X[train], y[train], groups=groups[train]).best_estimator_
    return report(name, y[test], model.predict(X[test]), score_of(model, X[test]))


if __name__ == "__main__":
    game, y_game, who, ch_game = load_game()
    crime, y_crime, session, ch_crime = load_crime()
    out = {}

    out["game"] = new_people("game, new people", zscore_within(spectral(game, ch_game), who), y_game, who)
    out["crime"] = new_people("crime, new people", zscore_within(spectral(crime, ch_crime), session), y_crime, session)

    # train on one dataset, test on the other, using only the channels they share
    shared = [c for c in ch_game if c in ch_crime]
    A = zscore_within(spectral(game[:, [ch_game.index(c) for c in shared]], shared), who)
    B = zscore_within(spectral(crime[:, [ch_crime.index(c) for c in shared]], shared), session)
    for name, Xtr, ytr, Xte, yte in [("game to crime", A, y_game, B, y_crime), ("crime to game", B, y_crime, A, y_game)]:
        model = pipe(LogisticRegression(C=0.1, max_iter=3000)).fit(Xtr, ytr)
        out[name] = report(name, yte, model.predict(Xte), score_of(model, Xte))
        if name == "game to crime":
            # trials from one person aren't independent, so also count sessions:
            # did the liar score higher than the honest person?
            s = score_of(model, B)
            wins = sum(s[(session == n) & (yte == 1)].mean() > s[(session == n) & (yte == 0)].mean() for n in np.unique(session))
            n = len(np.unique(session))
            p = binomtest(int(wins), n, 0.5, alternative="greater").pvalue
            print(f"   liar scored higher in {wins}/{n} sessions, p = {p:.2f}")
            out[name] |= {"sessions_won": int(wins), "sessions": n, "p_sessions": p}

    json.dump(out, open("results/strangers.json", "w"), indent=1)
