"""Window extraction, per-window features and covariance helpers.

window_features / window_covs use only the window itself, so they run live on the device
(one 1.4 s window in, one vector out). The re-centring helpers need a batch of unlabelled
windows from the same recording / test file."""
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

from common import EMG, IMU

FS = 250.0  # inferred: where a mains line is visible (14 of 33 files, diag.py) it sits at 0.200/0.240 cycles per row
WIN_S = 1.4


def _filters(fs):
    sos = [butter(4, [20, min(110, fs / 2 - 5)], btype="bandpass", fs=fs, output="sos")]
    for f0 in (50, 60, 100):
        if f0 < fs / 2 - 2:
            sos.append(tf2sos(*iirnotch(f0, 30, fs)))
    bands = [butter(4, b, btype="bandpass", fs=fs, output="sos") for b in ((20, 45), (45, 75), (75, 110))]
    return np.vstack(sos), bands


SOS, BANDS = _filters(FS)


def train_windows(train, g_off=None, r_off=None, crops=5):
    """Cut guided runs into 1.4 s windows. Yields (window rows, file, label, run id).
    train must be sorted by file, t. Same order every call, so models can be blended."""
    key = train["file"].astype(str) + "|" + train["label"].astype(str) + "|" + train["label_source"].astype(str)
    run = (key != key.shift()).cumsum()
    g = train["label_source"].eq("guided")
    by_file = {f: (d, d["t"].to_numpy()) for f, d in train.groupby("file")}
    for rid, r in train[g].groupby(run[g], sort=False):
        t = r["t"].to_numpy()
        dur = t[-1] - t[0]
        if dur < WIN_S - 0.1:
            continue
        rest = r["label"].iloc[0] == "rest"
        fixed = r_off if rest else g_off
        starts = fixed if fixed else np.linspace(0, max(dur - WIN_S, 0), 2 if rest else crops)
        d, tf = by_file[int(r["file"].iloc[0])]
        for s in np.unique(np.round(starts, 3)):
            w = d[(tf >= t[0] + s) & (tf < t[0] + s + WIN_S)]
            if len(w) >= 120:  # shortest test window has 120 rows
                yield w, int(r["file"].iloc[0]), r["label"].iloc[0], int(rid)


def val_windows(train, seed=7, g_at=None, r_at=None, jitter=0.15):
    """Test-like evaluation windows: ONE 1.4 s crop per guided run (gestures and 1.55 s rests;
    0.73 s rests skipped, as in the test), at a seeded random offset inside the run, or at
    g_at / r_at seconds after the cue (+- jitter) when given.
    About 50% rest per recording, 60 windows per recording, like a test file."""
    rng = np.random.RandomState(seed)
    key = train["file"].astype(str) + "|" + train["label"].astype(str) + "|" + train["label_source"].astype(str)
    run = (key != key.shift()).cumsum()
    g = train["label_source"].eq("guided")
    by_file = {f: (d, d["t"].to_numpy()) for f, d in train.groupby("file")}
    for rid, r in train[g].groupby(run[g], sort=False):
        t = r["t"].to_numpy()
        dur = t[-1] - t[0]
        if dur < WIN_S - 0.1:
            continue
        s = rng.uniform(0, max(dur - WIN_S, 0))
        at = r_at if r["label"].iloc[0] == "rest" else g_at
        if at is not None:  # fixed position (s after cue) +- jitter; may run into the next run
            s = at + rng.uniform(-jitter, jitter)
        d, tf = by_file[int(r["file"].iloc[0])]
        w = d[(tf >= t[0] + s) & (tf < t[0] + s + WIN_S)]
        if len(w) >= 120:
            yield w, int(r["file"].iloc[0]), r["label"].iloc[0], int(rid)


def emg_matrix(w):
    """EMG samples of one window (rows where a fresh EMG sample arrived), centred."""
    x = w[EMG].to_numpy(float)
    if "emg_new" in w and w["emg_new"].sum() > 32:
        x = x[w["emg_new"].to_numpy() == 1]
    return x - x.mean(0)


def imu_matrix(w):
    x = w[IMU].to_numpy(float)
    if "imu_new" in w and w["imu_new"].sum() > 8:
        x = x[w["imu_new"].to_numpy() == 1]
    return x - x.mean(0)


def _logm_spd(c):
    v, u = np.linalg.eigh(c)
    return (u * np.log(np.maximum(v, 1e-8))) @ u.T


def _cov(x):
    C = (x.T @ x) / len(x)
    return C / np.trace(C) + 1e-6 * np.eye(8)


def window_covs(w):
    """Covariance views for alignment: full band, three sub-bands, first and second half."""
    x = emg_matrix(w)
    ok = len(x) > 60
    xf = sosfiltfilt(SOS, x, axis=0) if ok else x
    views = [_cov(xf)]
    for sos in BANDS:
        views.append(_cov(sosfiltfilt(sos, x, axis=0) if ok else x))
    h = len(xf) // 2
    views += [_cov(xf[:h]), _cov(xf[h:])]
    views += [_cov(p) for p in np.array_split(xf, 3)]   # views 6-8: thirds
    return np.stack(views)


def aligned_tangent(covs, groups, ref=None, ref_groups=None):
    """Riemannian re-centring: whiten each covariance by its group's log-Euclidean mean,
    then take the matrix log. Groups are recordings / test files (no labels used).
    The mean comes from ref/ref_groups when given (test-like windows of the same file)."""
    if ref is None:
        ref, ref_groups = covs, groups
    out = np.zeros((len(covs), 36))
    iu = np.triu_indices(8)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
    for gval in np.unique(groups):
        m = groups == gval
        L = np.mean([_logm_spd(c) for c in ref[ref_groups == gval]], axis=0)
        v, u = np.linalg.eigh(L)
        isq = (u * np.exp(-0.5 * v)) @ u.T          # mean^(-1/2)
        for i in np.where(m)[0]:
            out[i] = _logm_spd(isq @ covs[i] @ isq)[iu] * scale
    return out


def aligned_covs(covs, groups, ref, ref_groups):
    """Covariances whitened by their file's log-Euclidean mean (computed from ref windows)."""
    out = np.empty_like(covs)
    for gval in np.unique(groups):
        L = np.mean([_logm_spd(c) for c in ref[ref_groups == gval]], axis=0)
        v, u = np.linalg.eigh(L)
        isq = (u * np.exp(-0.5 * v)) @ u.T
        m = groups == gval
        out[m] = isq @ covs[m] @ isq
    return out


def fit_csp(C, y, n_cls=6):
    """One-vs-rest CSP per band on aligned covariances (training windows only).
    Adapted from Arsen Zakaryan's public notebook (Apache-2.0), see README.
    Changed: works on per-file re-centred covariances; no source-recording weights.
    Returns per band an 8 x 18 filter matrix (top 2 + bottom 1 filters per class)."""
    W = []
    for b in range(C.shape[1]):
        means = [C[y == c, b].mean(0) for c in range(n_cls)]
        reg = 1e-3 * np.trace(C[:, b].mean(0)) / 8 * np.eye(8)
        ws = []
        for c in range(n_cls):
            rest = np.mean([means[k] for k in range(n_cls) if k != c], axis=0)
            _, vec = eigh(means[c] + reg, rest + reg)
            ws.append(vec[:, [-1, -2, 0]] / np.linalg.norm(vec[:, [-1, -2, 0]], axis=0))
        W.append(np.concatenate(ws, 1))
    return W


def csp_features(C, W):
    """Log relative variance of every CSP filter output, per band."""
    out = []
    for b, Wb in enumerate(W):
        v = np.einsum("fi,nij,fj->nf", Wb.T, C[:, b], Wb.T)
        out.append(np.log(np.maximum(v, 1e-12) / v.sum(1, keepdims=True)))
    return np.hstack(out)


def window_features(w):
    x = emg_matrix(w)
    xf = sosfiltfilt(SOS, x, axis=0) if len(x) > 60 else x
    n = len(xf)
    rms = np.sqrt((xf ** 2).mean(0)) + 1e-6
    tot = np.sqrt((rms ** 2).sum())
    f = {}
    # amplitude pattern, scale-free (divides out per-person gain)
    for i, c in enumerate(EMG):
        f[f"rel_rms_{c}"] = rms[i] / tot
        f[f"log_rms_{c}"] = np.log(rms[i])
    f["log_total_rms"] = np.log(tot)
    d = np.diff(xf, axis=0)
    for i, c in enumerate(EMG):
        f[f"wl_{c}"] = np.abs(d[:, i]).mean() / rms[i]                       # waveform length / rms
        f[f"zc_{c}"] = (np.diff(np.sign(xf[:, i])) != 0).mean()               # zero crossings
        f[f"ssc_{c}"] = (np.diff(np.sign(d[:, i])) != 0).mean()               # slope sign changes
        k = ((xf[:, i] - xf[:, i].mean()) ** 4).mean() / (rms[i] ** 4)
        f[f"kurt_{c}"] = np.log(k)
    # band energy shares
    for b, sos in enumerate(BANDS):
        xb = sosfiltfilt(sos, x, axis=0) if len(x) > 60 else x
        e = (xb ** 2).mean(0) + 1e-9
        for i, c in enumerate(EMG):
            f[f"band{b}_{c}"] = e[i] / (rms[i] ** 2)
    # time course: energy in thirds of the window (onset/offset of the gesture)
    for j, part in enumerate(np.array_split(xf, 3)):
        r = np.sqrt((part ** 2).mean(0)) + 1e-6
        for i, c in enumerate(EMG):
            f[f"third{j}_{c}"] = np.log(r[i] / rms[i])
    # spatial covariance (normalised by trace), log-matrix upper triangle
    C = (xf.T @ xf) / n
    C = C / np.trace(C) + 1e-6 * np.eye(8)
    L = _logm_spd(C)
    iu = np.triu_indices(8)
    for a, b in zip(*iu):
        f[f"cov_{a}{b}"] = L[a, b] * (1.0 if a == b else np.sqrt(2))
    # correlation of neighbouring channels (rotation-robust summary)
    R = np.corrcoef(xf.T)
    for k in (1, 2, 3, 4):
        f[f"corr_lag{k}"] = np.nanmean([R[i, (i + k) % 8] for i in range(8)])
    # classic EMG features robust across sessions: Hjorth, spectral moments, AR(4)
    spec = np.abs(np.fft.rfft(xf * np.hanning(n)[:, None], axis=0)) ** 2
    fr = np.fft.rfftfreq(n, 1 / FS)
    ps = spec / (spec.sum(0) + 1e-12)
    cum = np.cumsum(ps, axis=0)
    dd = np.diff(d, axis=0)
    for i, c in enumerate(EMG):
        v0, v1, v2 = xf[:, i].var() + 1e-12, d[:, i].var() + 1e-12, dd[:, i].var() + 1e-12
        mob = np.sqrt(v1 / v0)
        f[f"hj_mob_{c}"] = mob
        f[f"hj_cpx_{c}"] = np.sqrt(v2 / v1) / mob
        f[f"mnf_{c}"] = (fr * ps[:, i]).sum()
        f[f"mdf_{c}"] = fr[min(np.searchsorted(cum[:, i], 0.5), len(fr) - 1)]
        xi = xf[:, i] / rms[i]
        if n > 20:
            A = np.column_stack([xi[4 - k - 1:n - k - 1] for k in range(4)])
            coef = np.linalg.lstsq(A, xi[4:], rcond=None)[0]
            for k in range(4):
                f[f"ar{k}_{c}"] = coef[k]
    # IMU motion (window-centred, so orientation is gone; motion energy remains)
    m = imu_matrix(w)
    for i, c in enumerate(IMU):
        f[f"imu_std_{c}"] = m[:, i].std()
        f[f"imu_rng_{c}"] = np.ptp(m[:, i]) if len(m) else 0.0
    acc, gyr = m[:, :3], m[:, 3:]
    f["acc_mag_std"] = np.linalg.norm(acc, axis=1).std() if len(m) else 0.0
    f["gyr_mag_mean"] = np.linalg.norm(gyr, axis=1).mean() if len(m) else 0.0
    return f
