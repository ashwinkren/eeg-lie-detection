"""Load the cleaned trials and turn them into features."""
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler

SF = 100
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}


def load_game(folder="cleaned"):
    """Returns trials, labels (1 = lie), person ids and channel names."""
    files = sorted(Path(folder).glob("game_*.npz"))
    data = [np.load(f) for f in files]
    # recordings don't all have the same channels in the same order
    chans = [str(c) for c in data[0]["ch"] if all(c in d["ch"] for d in data)]
    X = np.concatenate([d["X"][:, [list(d["ch"]).index(c) for c in chans]] for d in data])
    y = np.concatenate([d["y"] for d in data])
    who = np.concatenate([[f.stem[5:]] * len(d["y"]) for f, d in zip(files, data)])
    return X, y, who, chans


def load_crime(folder="cleaned"):
    """Honest (role 1) vs liar (role 3). Returns trials, labels, session numbers and channel names."""
    data = [np.load(f) for f in sorted(Path(folder).glob("crime_*.npz"))]
    X = np.concatenate([d["X"] for d in data])
    session, _, role = np.concatenate([d["who"] for d in data]).T
    keep = np.isin(role, [1, 3])
    return X[keep], (role[keep] == 3).astype(int), session[keep], [str(c) for c in data[0]["ch"]]


def psd(X):
    """Welch's method: average the FFT of 1 s windows with 50% overlap."""
    win = np.stack([X[..., i:i + SF] for i in range(0, X.shape[-1] - SF + 1, SF // 2)], axis=-2)
    win = win - win.mean(-1, keepdims=True)
    hann = np.hanning(SF)
    power = np.abs(np.fft.rfft(win * hann)) ** 2 / (SF * (hann ** 2).sum())
    power[..., 1:-1] *= 2
    return np.fft.rfftfreq(SF, 1 / SF), power.mean(-2)


def spectral(X, chans):
    """Band power, band ratios and signal shape for every channel."""
    f, P = psd(X)
    band = {b: P[:, :, (f >= lo) & (f < hi)].sum(-1) for b, (lo, hi) in BANDS.items()}
    total = sum(band.values())
    p = P[:, :, (f >= 1) & (f <= 40)]
    p = p / p.sum(-1, keepdims=True)
    v0, v1, v2 = X.var(-1), np.diff(X).var(-1), np.diff(X, n=2).var(-1)
    mobility = np.sqrt(v1 / v0)

    feats = [np.log10(band[b]) for b in BANDS] + [band[b] / total for b in BANDS]
    feats += [np.log10(band["theta"] / band["beta"]), np.log10(band["theta"] / band["alpha"])]
    feats += [mobility, np.sqrt(v2 / v1) / mobility, -(p * np.log2(p)).sum(-1)]
    feats += [np.log10(v0), skew(X, axis=-1), kurtosis(X, axis=-1)]

    alpha = np.log10(band["alpha"])
    for left, right in [("F3", "F4"), ("C3", "C4"), ("P3", "P4"), ("O1", "O2")]:
        if left in chans and right in chans:
            feats.append((alpha[:, chans.index(right)] - alpha[:, chans.index(left)])[:, None])
    return np.hstack(feats)


def erp(X):
    """Average voltage in 30 ms steps over the first second after the card."""
    return X[:, :, :99].reshape(len(X), X.shape[1], 33, 3).mean(-1).reshape(len(X), -1)


def zscore_within(F, groups):
    """Everyone's EEG has a different baseline, so scale each person separately."""
    out = np.zeros(F.shape)
    for g in np.unique(groups):
        out[groups == g] = StandardScaler().fit_transform(F[groups == g])
    return np.nan_to_num(out)
