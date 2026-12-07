"""Statistical features fed to the head next to the FIN embeddings.

per 3-axis sensor, column order:
    0-2 mean, 3-5 standard deviation, 6-8 mean absolute deviation (x, y, z), 9 mean magnitude,
    10-39 normalised 10-bin histograms of x, y and z over each window's own range.

Sets ending in _trend add, per accelerometer axis, the mean of the window's second half minus the mean of its first:
the only features that see the order of time (the FIN embedding and the statistics above do not), e.g. which
posture a transition starts from.

inv7 (invariant7): seven accelerometer features that no rotation of the phone changes, for datasets that hold the
phone differently.
"""
import numpy as np

COLUMNS = {40: list(range(40)), 10: list(range(10)), 7: [0, 1, 2, 3, 4, 5, 9], 4: [0, 1, 2, 9], 0: []}
SETS = {  # name: (accelerometer columns, gyroscope columns)
    "acc40": (40, 0), "acc10": (10, 0), "acc7": (7, 0), "acc4": (4, 0), "none": (0, 0),
    "acc10_gyro10": (10, 10), "acc7_gyro7": (7, 7), "acc7_trend": (7, 0),
}
INVARIANT = {"inv7": 7}  # sets computed by their own function (invariant7), not from COLUMNS
TREND = 3  # columns added by a _trend set


def ignatov40(x, y, z):
    """The 40 features of one window (three 1-d axes, float64)."""
    n = len(x)
    f = [x.mean(), y.mean(), z.mean(), x.std(ddof=1), y.std(ddof=1), z.std(ddof=1)]
    f += [np.mean(np.abs(a - a.mean())) for a in (x, y, z)]
    f.append(np.mean(np.sqrt(x ** 2 + y ** 2 + z ** 2)))
    for a in (x, y, z):
        lo, hi = a.min(), a.max()
        width = (hi - lo) / 10 or 1.0
        edges = np.linspace(lo - width / 2, hi + width / 2, 11)
        f.extend(np.histogram(a, bins=edges)[0] / n)
    return np.array(f)


def sensor40(windows):
    """(n, 40) for (n, 3, T) windows of one 3-axis sensor."""
    return np.stack([ignatov40(*w) for w in windows.astype(np.float64)])


def compute(windows, name):
    """(n, k) features of the named set for (n, C, T) windows (C = 3, or 6 with a gyroscope). A torch tensor gives a
    torch result through the same columns (sets without histograms only), so the phone model (bifin.deploy) runs this
    very function."""
    if name in INVARIANT:
        return invariant7(windows)
    n_acc, n_gyro = SETS[name]
    if not isinstance(windows, np.ndarray):
        return _compute_torch(windows, name, n_acc, n_gyro)
    parts = [] if n_acc == 0 else [sensor40(windows[:, :3])[:, COLUMNS[n_acc]]]
    if n_gyro:
        parts.append(sensor40(windows[:, 3:6])[:, COLUMNS[n_gyro]])
    if name.endswith("_trend"):
        parts.append(trend(windows[:, :3]))
    return np.concatenate(parts, axis=1) if parts else np.zeros((len(windows), 0))


def _basic_torch(w):
    """Columns 0-9 of ignatov40 for (n, 3, T) torch windows: mean, standard deviation (ddof 1), mean absolute
    deviation, mean magnitude."""
    import torch

    mean = w.mean(-1)
    return torch.cat([mean, w.std(-1, unbiased=True), (w - mean[..., None]).abs().mean(-1),
                      (w ** 2).sum(1).sqrt().mean(-1, keepdim=True)], dim=1)


def _compute_torch(windows, name, n_acc, n_gyro):
    import torch

    if 40 in (n_acc, n_gyro):
        raise ValueError("histogram features are computed in NumPy only")
    parts = [] if n_acc == 0 else [_basic_torch(windows[:, :3])[:, COLUMNS[n_acc]]]
    if n_gyro:
        parts.append(_basic_torch(windows[:, 3:6])[:, COLUMNS[n_gyro]])
    if name.endswith("_trend"):
        parts.append(trend(windows[:, :3]))
    return torch.cat(parts, dim=1) if parts else windows.new_zeros((windows.shape[0], 0))


def trend(windows):
    """(n, 3): mean of the second half minus mean of the first half, per axis."""
    half = windows.shape[-1] // 2
    w = windows.astype(np.float64) if isinstance(windows, np.ndarray) else windows
    return w[..., -half:].mean(-1) - w[..., :half].mean(-1)


def invariant7(windows, eps=1e-6):
    """(n, 7) from the accelerometer of (n, C, T) windows (NumPy or torch), unchanged by any rotation of the phone:
    the s.d. along the window's three principal axes (square roots of the eigenvalues of its 3 x 3 covariance, largest
    first), the mean and s.d. (ddof 1) of the magnitude |a|, and the ratios s2 / s1 and s3 / s1 (also unchanged by
    the sensor's gain: whether the motion is along one line, in a plane or in all directions)."""
    if isinstance(windows, np.ndarray):
        a = windows[:, :3].astype(np.float64)
        c = a - a.mean(-1, keepdims=True)
        s = np.sqrt(np.linalg.eigvalsh(c @ c.transpose(0, 2, 1) / (a.shape[-1] - 1))[:, ::-1].clip(0))
        mag = np.sqrt((a ** 2).sum(1))
        return np.concatenate([s, mag.mean(-1, keepdims=True), mag.std(-1, ddof=1, keepdims=True),
                               s[:, 1:] / (s[:, :1] + eps)], axis=1)
    import torch

    a = windows[:, :3]
    c = a - a.mean(-1, keepdim=True)
    s = torch.linalg.eigvalsh(c @ c.transpose(1, 2) / (a.shape[-1] - 1)).flip(-1).clamp_min(0).sqrt()
    mag = (a ** 2).sum(1).sqrt()
    return torch.cat([s, mag.mean(-1, keepdim=True), mag.std(-1, unbiased=True, keepdim=True),
                      s[:, 1:] / (s[:, :1] + eps)], dim=1)


def size(name):
    if name in INVARIANT:
        return INVARIANT[name]
    n_acc, n_gyro = SETS[name]
    return len(COLUMNS[n_acc]) + len(COLUMNS[n_gyro]) + (TREND if name.endswith("_trend") else 0)


class Standardiser:
    """z-score with the statistics of the training windows; constant columns are left unscaled."""

    def __init__(self, train):
        self.mu, sd = train.mean(0), train.std(0)
        self.sd = np.where(sd < 1e-8, 1.0, sd)

    def __call__(self, f):
        return ((f - self.mu) / self.sd).astype(np.float32)
