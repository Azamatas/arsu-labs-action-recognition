"""Multi-placement datasets: the same people recorded with inertial sensors on several body positions at once, for
cross-placement experiments (protocols.placement). Every placement has an accelerometer (m/s^2, gravity kept) and a
gyroscope (rad/s); windows are cut as in DAGHAR: 3 s at 20 Hz (6 x 60), not overlapping, per subject, activity and
contiguous recording.

    x, y, subject = read("shoaib", "belt")      # x (n, 6, 60) float32, y (n,), subject (n,)
    CLASSES["shoaib"], PLACEMENTS["shoaib"]

Sources (datasets/<folder>/SOURCE.txt):
  realworld  RealWorld 2016 (Sztyler & Stuckenschmidt): 15 subjects, 7 phones/watch (chest, forearm, head, shin,
             thigh, upper arm, waist), ~50 Hz with irregular timestamps; accelerometer and gyroscope are logged
             separately and aligned here on a common time grid. 8 activities.
  shoaib     Shoaib et al. 2014: 10 subjects, 5 phones (left and right trouser pocket, wrist, upper arm, belt), 50 Hz,
             7 activities.
  dsads      Daily and Sports Activities (Altun & Barshan): 8 subjects, 5 IMUs (torso, right and left arm, right and
             left leg), 25 Hz, 19 activities; the sixty 5 s segments of a recording are consecutive and are joined.
  pamap2     PAMAP2 protocol (Reiss & Stricker): 9 subjects, 3 IMUs (hand, chest, ankle), 100 Hz, the 12 protocol
             activities; the +-16 g accelerometer is used; wireless drop-outs up to 1 s are interpolated, longer
             ones split the recording.
  mhealth    MHEALTH (Banos et al.): 10 subjects, 2 IMUs with a gyroscope (left ankle, right lower arm; the chest unit
             has no gyroscope), 50 Hz, 12 activities. The readme says deg/s, but the values match rad/s (mean
             |rate| ~0.5 over all activities, as in the other datasets), so they are used as they are.
"""
import glob
import io
import os
import re
import zipfile

import numpy as np
from scipy.signal import resample_poly

from . import DATASETS
from .cache import cached

RATE, WINDOW = 20, 60

PLACEMENTS = {
    "realworld": ("chest", "forearm", "head", "shin", "thigh", "upperarm", "waist"),
    "shoaib": ("left_pocket", "right_pocket", "wrist", "upper_arm", "belt"),
    "dsads": ("torso", "right_arm", "left_arm", "right_leg", "left_leg"),
    "pamap2": ("hand", "chest", "ankle"),
    "mhealth": ("ankle", "lower_arm"),
}
CLASSES = {
    "realworld": ("climbingdown", "climbingup", "jumping", "lying", "running", "sitting", "standing", "walking"),
    "shoaib": ("walking", "sitting", "standing", "jogging", "biking", "upstairs", "downstairs"),
    "dsads": ("sitting", "standing", "lying_back", "lying_right", "ascending_stairs", "descending_stairs",
              "standing_elevator", "moving_elevator", "walking_parking_lot", "walking_treadmill_flat",
              "walking_treadmill_inclined", "running_treadmill", "stepper", "cross_trainer", "cycling_horizontal",
              "cycling_vertical", "rowing", "jumping", "basketball"),
    "pamap2": ("lying", "sitting", "standing", "walking", "running", "cycling", "nordic_walking", "ascending_stairs",
               "descending_stairs", "vacuum_cleaning", "ironing", "rope_jumping"),
    "mhealth": ("standing", "sitting", "lying", "walking", "climbing_stairs", "waist_bends", "arms_elevation",
                "knees_bending", "cycling", "jogging", "running", "jump_front_back"),
}


def _windows(signal, rate):
    """(T, 6) at `rate` Hz -> (n, 6, 60) windows at 20 Hz."""
    num, den = {50: (2, 5), 25: (4, 5), 100: (1, 5)}[rate]
    s = resample_poly(signal, num, den, axis=0)
    n = len(s) // WINDOW
    return s[:n * WINDOW].reshape(n, WINDOW, 6).transpose(0, 2, 1).astype(np.float32)


def _pack(segments, placement):
    """segments: [(placement, label, subject, (T, 6) signal, rate)] -> arrays of one placement."""
    xs, ys, ss = [], [], []
    for p, label, subject, signal, rate in segments:
        if p != placement:
            continue
        w = _windows(signal, rate)
        xs.append(w), ys.append(np.full(len(w), label)), ss.append(np.full(len(w), subject))
    return {"x": np.concatenate(xs), "y": np.concatenate(ys), "subject": np.concatenate(ss)}


# ----- RealWorld -----

_RW_NAME = re.compile(r"^(?:Accelerometer|acc|Gyroscope|gyr)_([a-z]+)_(?:(\d+)_)?([a-z]+)\.csv$")
_RW_PART = re.compile(r"_(\d+)_csv\.zip$")


def _rw_files(zf, part=None):
    """Yield (activity, part, position, csv bytes) from a RealWorld zip, descending into nested zips."""
    for name in zf.namelist():
        base = os.path.basename(name)
        if base.endswith(".zip"):
            m = _RW_PART.search(base)
            with zipfile.ZipFile(io.BytesIO(zf.read(name))) as inner:
                yield from _rw_files(inner, int(m.group(1)) if m else 1)
            continue
        m = _RW_NAME.match(base)
        if m:
            yield m.group(1), int(m.group(2) or part or 1), m.group(3), zf.read(name)


def _rw_read(raw):
    a = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1, usecols=(1, 2, 3, 4))
    a = a[np.argsort(a[:, 0], kind="stable")]
    _, keep = np.unique(a[:, 0], return_index=True)
    return a[keep]


def _realworld_segments():
    root = os.path.join(DATASETS, "RealWorld2016")
    positions = {"upperarm": "upperarm"}
    segments = []
    for subject in range(1, 16):
        data = {}
        for sensor in ("acc", "gyr"):
            for z in glob.glob(os.path.join(root, f"proband{subject}", "data", f"{sensor}_*_csv.zip")):
                with zipfile.ZipFile(z) as zf:
                    for activity, part, position, raw in _rw_files(zf):
                        data[(sensor, activity, part, positions.get(position, position))] = _rw_read(raw)
        for (sensor, activity, part, position), acc in data.items():
            if sensor != "acc" or ("gyr", activity, part, position) not in data:
                continue
            if position not in PLACEMENTS["realworld"] or activity not in CLASSES["realworld"]:
                continue
            gyr = data[("gyr", activity, part, position)]
            t0, t1 = max(acc[0, 0], gyr[0, 0]), min(acc[-1, 0], gyr[-1, 0])
            if t1 - t0 < 3000:
                continue
            grid = np.arange(t0, t1, 20.0)  # ms, 50 Hz
            signal = np.stack([np.interp(grid, s[:, 0], s[:, i]) for s in (acc, gyr) for i in (1, 2, 3)], axis=1)
            segments.append((position, CLASSES["realworld"].index(activity), subject, signal, 50))
    return segments


# ----- Shoaib -----

def _shoaib_segments():
    root = os.path.join(DATASETS, "Shoaib2014", "DataSet")
    names = {"Left_pocket": "left_pocket", "Right_pocket": "right_pocket", "Wrist": "wrist",
             "Upper_arm": "upper_arm", "Belt": "belt"}
    segments = []
    for subject in range(1, 11):
        with open(os.path.join(root, f"Participant_{subject}.csv"), encoding="utf-8") as fh:
            top = fh.readline().rstrip("\n").split(",")
            fh.readline()
            rows = [line.rstrip("\n").split(",") for line in fh if line.strip()]
        starts = [i for i, v in enumerate(top) if v in names]  # each block: time, A xyz, L xyz, G xyz, M xyz
        labels = np.array([r[starts[-1] + 13].strip().lower() for r in rows])
        cut = np.flatnonzero(labels[1:] != labels[:-1]) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(rows)]):
            label = labels[a]
            if label not in CLASSES["shoaib"]:
                continue
            for s in starts:
                cols = [s + 1, s + 2, s + 3, s + 7, s + 8, s + 9]
                signal = np.array([[float(r[c]) for c in cols] for r in rows[a:b]])
                segments.append((names[top[s]], CLASSES["shoaib"].index(label), subject, signal, 50))
    return segments


# ----- DSADS -----

def _dsads_segments():
    root = os.path.join(DATASETS, "DSADS", "data")
    segments = []
    for a in range(1, 20):
        for subject in range(1, 9):
            files = sorted(glob.glob(os.path.join(root, f"a{a:02d}", f"p{subject}", "s*.txt")))
            rec = np.concatenate([np.loadtxt(f, delimiter=",") for f in files])  # (T, 45): 5 units x (acc, gyr, mag)
            for u, position in enumerate(PLACEMENTS["dsads"]):
                segments.append((position, a - 1, subject, rec[:, 9 * u:9 * u + 6], 25))
    return segments


# ----- PAMAP2 -----

_PAMAP2_IDS = (1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24)


def _runs(mask):
    """(start, end) of the runs of True in a boolean array."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))


def _pamap2_segments():
    root = os.path.join(DATASETS, "PAMAP2", "PAMAP2_Dataset", "Protocol")
    offsets = {"hand": 3, "chest": 20, "ankle": 37}  # temperature, acc16 (+1..3), acc6, gyro (+7..9), mag, orientation
    segments = []
    for f in sorted(glob.glob(os.path.join(root, "subject1*.dat"))):
        subject = int(os.path.basename(f)[7:10]) - 100
        d = np.loadtxt(f)
        for position, o in offsets.items():
            cols = [o + 1, o + 2, o + 3, o + 7, o + 8, o + 9]
            sig, act = d[:, cols], d[:, 1].astype(int)
            ok = ~np.isnan(sig).any(1)
            for label in _PAMAP2_IDS:
                for a, b in _runs(act == label):
                    seg, good = sig[a:b], ok[a:b]
                    # wireless drop-outs: gaps up to 1 s are interpolated, longer ones split the recording
                    bad = ~good
                    long_gap = np.zeros_like(bad)
                    for s, e in _runs(bad):
                        long_gap[s:e] = e - s > 100
                    t = np.flatnonzero(good)
                    if len(t) < 2:
                        continue
                    seg = np.stack([np.interp(np.arange(len(seg)), t, seg[t, i]) for i in range(6)], axis=1)
                    for s, e in _runs(~long_gap):
                        segments.append((position, _PAMAP2_IDS.index(label), subject, seg[s:e], 100))
    return segments


# ----- MHEALTH -----

def _mhealth_segments():
    root = os.path.join(DATASETS, "MHEALTH", "MHEALTHDATASET")
    cols = {"ankle": (5, 6, 7, 8, 9, 10), "lower_arm": (14, 15, 16, 17, 18, 19)}  # 0-based: acc xyz, gyro xyz
    segments = []
    for subject in range(1, 11):
        d = np.loadtxt(os.path.join(root, f"mHealth_subject{subject}.log"))
        act = d[:, 23].astype(int)
        for position, c in cols.items():
            sig = d[:, list(c)]
            for label in range(1, 13):
                for a, b in _runs(act == label):
                    segments.append((position, label - 1, subject, sig[a:b], 50))
    return segments


_SEGMENTS = {"realworld": _realworld_segments, "shoaib": _shoaib_segments, "dsads": _dsads_segments,
             "pamap2": _pamap2_segments, "mhealth": _mhealth_segments}


def _build(dataset):
    segments = _SEGMENTS[dataset]()
    out = {}
    for p in PLACEMENTS[dataset]:
        for k, v in _pack(segments, p).items():
            out[f"{p}|{k}"] = v
    return out


def read(dataset, placement):
    """(x (n, 6, 60) float32: accelerometer x y z, gyroscope x y z; y (n,) class index; subject (n,))."""
    d = cached(f"placement_{dataset}", lambda: _build(dataset))
    return d[f"{placement}|x"], d[f"{placement}|y"], d[f"{placement}|subject"]
