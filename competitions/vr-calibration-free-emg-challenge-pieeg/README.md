# VR Calibration-Free EMG Challenge (PiEEG)

Competition: https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg
Metric: macro F1 over 6 classes (rest, fist, open, point, pinch, thumb-up)

Classify 1.36 s windows of 8-channel forearm EMG plus IMU from users the model has never seen,
with no per-user calibration.

## Data facts the approach relies on

- 28 training recordings of about 180 s. Each has 75 guided runs: 30 gestures (about 2.97 s),
  30 rests (about 1.55 s) and 15 short rests (about 0.73 s). The test has 5 files and 348
  windows, about half of them rest. The test has no short rests.
- Filtering assumes 250 Hz per row. `diag.py` finds a clear mains line (0.200 / 0.240 /
  0.480 cycles per row, i.e. 50 / 60 / 120 Hz at 250 Hz) in 14 of 33 files, at rates from
  about 206 to 240 rows per second. The other 19 files, including the slowest ones
  (163-182 rows per second), show no such line, so the assumption is unconfirmed there.
- EMG gain differs about 100x between recordings, so every amplitude feature is relative.

## Approach

All code is in `src/` and runs as private Kaggle kernels (`kaggle_run.py`).

- **Windows.** Training uses 1.4 s crops spread over every guided run: 5 per gesture and
  2 per rest. Evaluation uses one crop per run at a seeded random position. That gives about
  60 windows and 50% rest per recording, like a test file. Every configuration is scored on
  the same evaluation windows.
- **Features per window.**
  - Relative and log RMS, waveform length, zero crossings, slope sign changes, kurtosis.
  - Band-energy shares, energy in thirds of the window, neighbour correlations.
  - Hjorth parameters, mean and median frequency, AR(4).
  - IMU motion.
- **Per-file adaptation (batch statistics, declared).** These use no labels. Recording and
  action ids only group windows, folds and statistics; no id is a feature.
  - Features are z-scored within each recording or test file.
  - Nine covariance views (full band, 3 sub-bands, 2 halves, 3 thirds) are re-centred by
    the file's log-Euclidean mean and mapped to tangent space.
  - For a training recording, the statistics come from its test-like evaluation windows.
    For a test file, they come from its own windows.
- **CSP.** One-vs-rest CSP log-variances on the re-centred covariances. The filters are
  fitted inside each fold, on training windows only.
- **Models.**
  - RBF SVM.
  - LightGBM.
  - RBF kernel ridge. Its training recordings are weighted by kernel-mean similarity to the
    target file.
  - The three are averaged in log space.
- **Smoothing (batch).** Each window's votes are averaged 50/50 with its two most similar
  windows in the same file.

CV is 7 folds of 4 recordings, and a recording is never on both sides. Person ids are not
available, so people may be shared across folds. Kernel ridge and CSP were checked on two
evaluation draws (seeds 7 and 11). The draws reuse the same 28 recordings, so they are not
independent. Most rejected ideas were checked on seed 7 only.

Kernel ridge with source-recording weighting, neighbour smoothing and the CSP filters are
adapted, including their constants, from the public notebook "Aura EMG | Hum Removal with
Held-Out Checks" by Arsen Zakaryan (Apache-2.0):
https://www.kaggle.com/code/arsen123/aura-emg-hum-removal-with-held-out-checks

## Results

CV macro F1 on test-like evaluation windows:

| Configuration | Seed 7 | Seed 11 | Centred |
|---------------|--------|---------|---------|
| Mid-run crops, SVM + LightGBM + smoothing | 0.687 | — | — |
| Spread crops, SVM + LightGBM + smoothing | 0.704 | 0.710 | — |
| + kernel ridge | 0.715 | 0.722 | — |
| **+ CSP (final)** | **0.718** | **0.724** | **0.731** |
| Live-ready: no batch statistics, no smoothing | 0.629 | — | — |

Tried and dropped (change in CV against the configuration it was added to):

| Idea | Change |
|------|--------|
| Per-class bias weights (nested) | -0.008 |
| Median/IQR per-file scaling | -0.012 |
| Pseudo-label self-training per file | -0.002 |
| Per-file channel rotation / flip alignment | -0.029 |
| Logistic regression in the ensemble | -0.012 |
| Denser crops (9 per gesture) | 0.000 |
| About 250 extra features and 7 more covariance views | +0.002 / +0.004 / -0.007 (seed 7 / 11 / centred) |
| 1D CNN with Euclidean alignment, in the ensemble (0.46 alone) | -0.012 |
| Common-average reference | +0.011, 95% interval -0.013 to +0.037 |
| Hum removal at the measured frequency | -0.006 |
| Per-file rank normalisation | -0.005 |
| Resampling windows to a fixed length | -0.013 |
| Kernel-ridge source weighting off | 0.000 |

With 28 recordings and a per-recording std of about 0.25, the standard error of a
per-recording mean is about 0.05. No step in these tables is statistically separated by
that yardstick (paired differences were not computed), and the CSP gain (+0.003 / +0.002) is
well inside noise. About 30 configurations were scored on the same recordings, so the best
CV is optimistic.

For the final model, F1 for single recordings ranges from 0.19 to 0.98 (seed 7). Recordings
5, 9, 11, 13, 22 and 24 stay below 0.4 on both draws; the cause is unknown. Pinch is the
weakest class (F1 about 0.5).

Submissions:

| Submission | CV | Public LB | Private LB |
|------------|----|-----------|------------|
| `best_bias`: mid crops, SVM + LightGBM, per-class bias (earlier version of `train.py`) | 0.697 (older validation, not comparable) | 0.69066 | 0.68668 |
| **`s_krr_csp`: final configuration above** | 0.718 | 0.65835 | **0.69747** |

**Private rank: 150 of 458** (public rank 242), as shown on 2026-12-01, before verification.
The two submissions differ on 45 of 348 windows. The public LB preferred `best_bias`; the
private LB preferred `s_krr_csp`. With a gap of 0.011 between them, neither result shows
that one is better. Both scored below their CV.

The predictions do not use protocol order, durations, timestamps, action ids, annotation
columns or expected class counts, and nothing matches test files to training recordings by
hand. One limit on that: both submissions train on all 28 recordings, and public notebooks
claim that training and test data overlap. Kernel ridge also gives more weight to training
recordings that resemble the target file, so an overlap could have helped it. Retraining
without the recording in question (`--drop-train`) changed 14 of 348 predictions.

## Why the LB may sit below CV

This was written before the private scores were known.

`audit.py` shows that 7 recordings (10, 11, 15, 16, 22, 23, 24) carry strong 60 Hz hum and
score a mean F1 of 0.50, against 0.75 for the other 21. Test files 3 and 5, 170 of the 348
windows, look like that group. The grouping was made after seeing the scores, and removing
the hum does not help, so hum may only mark a different site, device or set of people.

The base model's CV is 0.7175 with a 95% interval of 0.63 to 0.80 over recordings
(`compare.py`), so steps of about 0.01 cannot be told apart.

## Run

Kaggle CLI and uv are needed. Every step runs on Kaggle.

    cd src
    uv run python kaggle_run.py push prep.py --internet           # Excel to parquet + EDA
    uv run python kaggle_run.py push train.py --after prep -- s_krr_csp \
        --session-norm --riemann --views more --crops 5 --models svm,lgb,krr --csp --smooth
    uv run python kaggle_run.py watch emg-s-krr-csp               # prints RESULT lines
    uv run python kaggle_run.py fetch emg-s-krr-csp               # outputs to data/kernels/

`best_bias.py` is the frozen script behind the other submission.
`--val-seed 11` and `--val-at 0.8,0.1` give the other two evaluation setups. `diag.py`
checks the sampling clock, `audit.py` the signal quality per file, and `compare.py` whether a
gain between two runs exceeds the noise between recordings.

## Credits and license

`krr_predict` and `smooth` in `src/train.py` and `fit_csp` in `src/features.py` are adapted from:

> Arsen Zakaryan, *Aura EMG | Hum Removal with Held-Out Checks*, Kaggle, 2026.
> https://www.kaggle.com/code/arsen123/aura-emg-hum-removal-with-held-out-checks (Apache-2.0)

Those three functions are under Apache-2.0 ([text](THIRD_PARTY_LICENSE.md)); each one notes what
was changed. The rest of the code in this folder has no license. Competition data is not
included, and the competition rules allow its use only for the competition.
