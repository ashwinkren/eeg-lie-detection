"""Clean the raw recordings and save one .npz per person (game) or session (crime).

usage: python src/clean.py path/to/downloads
Looks for Raw.zip (deception game) and session1.zip ... session17.zip (mock crime).
"""
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import mne
import numpy as np
import scipy.io

mne.set_log_level("ERROR")

SF = 100      # Hz after resampling
WIN = 3       # seconds per trial
OUT = Path("cleaned")
TRUTH, LIE = "Stimulus/S 32", "Stimulus/S 33"


def filter_raw(raw, line_freq):
    raw.notch_filter(line_freq).filter(1, 40).resample(SF)
    return raw.set_eeg_reference("average")


def remove_blinks(epochs, eog=None):
    ica = mne.preprocessing.ICA(n_components=15, random_state=42).fit(epochs, picks="eeg")
    ica.exclude = ica.find_bads_eog(epochs, ch_name=eog)[0][:2]
    return ica.apply(epochs.copy())


def not_noisy(X):
    # drop trials with a swing more than 5x this person's median
    ptp = np.ptp(X, axis=-1).max(axis=1)
    return ptp < 5 * np.median(ptp)


def load_player(vhdr):
    # a few headers have a broken [Comment] section that crashes the reader
    text = vhdr.read_text(encoding="latin-1")
    vhdr.write_text(text.split("[Comment]")[0], encoding="latin-1")

    raw = mne.io.read_raw_brainvision(vhdr, preload=True)
    raw.set_channel_types({c: "eog" for c in raw.ch_names if "EOG" in c})
    raw.drop_channels([c for c in raw.ch_names if c == "Oz"])   # dead channel, noted in the paper
    raw.set_montage("standard_1020", on_missing="ignore")
    filter_raw(raw, 60)

    events, ids = mne.events_from_annotations(raw)
    events = events[np.isin(events[:, 2], [ids[TRUTH], ids[LIE]])]
    events[:, 2] = events[:, 2] == ids[LIE]

    epochs = mne.Epochs(raw, events, tmin=0, tmax=WIN - 1 / SF, baseline=None, preload=True)
    epochs = remove_blinks(epochs).pick("eeg")
    return epochs[not_noisy(epochs.get_data())]


def clean_game(raw_zip):
    with zipfile.ZipFile(raw_zip) as z:
        players = {}
        for name in z.namelist():
            if m := re.search(r"Player_(sub\d+)\.(vhdr|vmrk|eeg)$", name):
                players.setdefault(m[1], []).append(name)

        for person, names in sorted(players.items()):
            out = OUT / f"game_{person}.npz"
            if out.exists() or len(names) < 3:
                continue
            with tempfile.TemporaryDirectory() as tmp:
                for name in names:
                    (Path(tmp) / Path(name).name).write_bytes(z.read(name))
                epochs = load_player(Path(tmp) / f"Player_{person}.vhdr")
            np.savez(out, X=epochs.get_data(), y=epochs.events[:, 2], ch=epochs.ch_names)
            print(person, len(epochs), "trials", flush=True)


def load_question(mat):
    m = scipy.io.loadmat(mat, simplify_cells=True)["EEGStruct"]
    sf, chans = float(m["sampling_rate"]), [str(c) for c in m["channels"]]
    start = int(m["events"]["thinking_start"]) - 1
    # take 2 s of padding on each side so the filters don't ring, then cut it off
    seg = m["data"][:, start - int(2 * sf): start + int((WIN + 2) * sf)]
    raw = filter_raw(mne.io.RawArray(seg, mne.create_info(chans, sf, "eeg")), 50)
    return raw.get_data()[:, 2 * SF: (2 + WIN) * SF], chans


def clean_crime(session_zip):
    n = int(re.search(r"session(\d+)", session_zip.name)[1])
    out = OUT / f"crime_{n:02d}.npz"
    if out.exists():
        return
    X, who = [], []
    with zipfile.ZipFile(session_zip) as z, tempfile.TemporaryDirectory() as tmp:
        for name in sorted(z.namelist()):
            m = re.search(r"Session(\d+)_P(\d+)_R(\d+)_Q(\d+)\.mat$", name)
            if not m or int(m[4]) == 0:      # Q00 is a practice question
                continue
            path = Path(tmp) / Path(name).name
            path.write_bytes(z.read(name))
            x, chans = load_question(path)
            path.unlink()
            X.append(x)
            who.append([int(v) for v in m.groups()[:3]])
    X, who = np.array(X), np.array(who)

    # no eye channel here, so use the two electrodes right above the eyes
    info = mne.create_info(chans, SF, "eeg")
    info.set_montage("standard_1020")
    keep = np.zeros(len(X), bool)
    for p in np.unique(who[:, 1]):
        i = np.where(who[:, 1] == p)[0]
        X[i] = remove_blinks(mne.EpochsArray(X[i], info), eog=["Fp1", "Fp2"]).get_data()
        keep[i] = not_noisy(X[i])
    np.savez(out, X=X[keep], who=who[keep], ch=chans)
    print("session", n, keep.sum(), "trials", flush=True)


if __name__ == "__main__":
    data = Path(sys.argv[1])
    OUT.mkdir(exist_ok=True)
    for path in data.rglob("Raw.zip"):
        clean_game(path)
    for path in sorted(data.rglob("session*.zip")):
        clean_crime(path)
