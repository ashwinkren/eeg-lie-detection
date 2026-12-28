# EEG lie detection

Can you tell from someone's brain waves whether they are lying?

I tested this on two public EEG datasets: 57 people and about 6,100 trials. The short answer is that it works if the model has seen that person before, and it does not work at all on a stranger.

## Results

Every number below is from a test set the model never trained on.

### Trained on some people, tested on others

| Test | Accuracy | AUC | p |
|---|---|---|---|
| Deception game, 6 new people | 51% | 0.52 | 0.16 |
| Mock crime, 5 new sessions | 38% | 0.42 | 0.99 |
| Train on game, test on crime | 57% | 0.58 | 0.001 |
| Train on crime, test on game | 50% | 0.50 | 0.51 |

Chance is 50%. Nothing here is usable. The one result with a small p-value (game to crime) does not hold up: trials from the same person are not independent, since each person in the crime dataset is either honest or a liar for the whole session. Counting sessions instead of trials, the liar scored higher in 12 of 17, p = 0.07.

I also tried the usual fixes for this problem, including Riemannian re-centering per person and xDAWN pooled across people. They stayed between 0.49 and 0.52 AUC.

### One model per person

Each person gets their own model, cross-validated inside their own trials, so no trial is ever predicted by a model that saw it.

| Model | Mean AUC | People above chance | p |
|---|---|---|---|
| Band power + logistic regression | 0.56 | 19 / 23 | 0.0007 |
| + ERP features, shrinkage LDA | 0.67 | 23 / 23 | 1e-07 |
| + xDAWN and Riemannian geometry | **0.68** | **23 / 23** | 1e-07 |

The last one gets 63% of trials right across all 5,642 of them. Best person 0.96 AUC, worst 0.53. For comparison, the paper that published the deception game dataset reported about 55% with a deep CNN.

Cutting each person's training trials in half drops AUC from 0.67 to 0.63, so more calibration data per person would probably help.

K-means and DBSCAN on the same features found nothing that lines up with lying (ARI about 0).

## What this means

Lying leaves a trace in EEG, but the trace is person-specific. Any product built on this needs to calibrate on each new user. That calibration step is one of the reasons consumer EEG headsets are hard to sell, and it is the problem I now work on at USC's Song Lab at the level of single neurons.

## How it works

1. **Clean.** Notch filter at the local power line frequency, 1-40 Hz band-pass, resample to 100 Hz, average reference, cut into 3-second trials, remove eye blinks with ICA, drop trials with a swing more than 5x that person's median.
2. **Features.** Band power per channel (delta through gamma), theta/beta and theta/alpha ratios, alpha asymmetry, Hjorth parameters, spectral entropy, variance, skew and kurtosis. Everything is z-scored within each person, because baseline EEG differs a lot between people. The personal models add ERP features: average voltage in 30 ms steps over the first second after the card appears.
3. **Split by person, never by trial.** If one person's trials land in both train and test, the model can score well by recognizing the person instead of the lie.
4. **Check.** Binomial test against chance, and a permutation test that retrains on shuffled labels 100 times.

## Data

Neither dataset is in this repo. Download both from figshare and point the script at them.

- Deception game ([10.6084/m9.figshare.24760827](https://doi.org/10.6084/m9.figshare.24760827)): 24 players, BrainVision. The screen told each player to lie or tell the truth about a card, so every trial has a known label. One recording has no usable markers, leaving 23 people.
- Mock crime ([10.6084/m9.figshare.32302035](https://doi.org/10.6084/m9.figshare.32302035)): 51 people in 17 sessions, BioSemi. Each person was assigned a role. I use honest vs liar, and the window while they think about their answer.

## Running it

```
pip install -r requirements.txt
python clean.py ~/Downloads     # writes cleaned/, about 10 s per person
python personal.py              # one model per person
python strangers.py             # cross-person and cross-dataset
```

`clean.py` looks for `Raw.zip` and `session*.zip` anywhere under the folder you give it, so unzipping the figshare downloads once is enough. It skips anyone already in `cleaned/`.

## Files

| File | What it does |
|---|---|
| `clean.py` | Raw recordings to clean trials, one `.npz` per person or session |
| `features.py` | Loading, Welch spectrum, features, per-person scaling |
| `personal.py` | Per-person models, the three versions in the table above |
| `strangers.py` | Cross-person and cross-dataset tests |

The Welch spectrum is written out by hand rather than called from SciPy, since the point was to understand it. `features.psd` matches `scipy.signal.welch` to floating-point precision.

Ashwin Rengarajan, October 2026.
