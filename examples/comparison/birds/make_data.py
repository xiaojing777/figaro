"""The synthetic data of the comparison: one field recording, and results that were made up. Needs scipy.

    python make_data.py                writes data/example.npz, data/results.csv and data/species.csv
"""
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import spectrogram

OUT = Path(__file__).resolve().parent / "data"
RATE, SECONDS = 16000, 12.0
rng = np.random.default_rng(7)
t = np.arange(int(RATE * SECONDS)) / RATE
sound = 0.05 * rng.normal(size=t.size)
sound += 0.10 * np.convolve(rng.normal(size=t.size), np.ones(24) / 24, "same")         # wind
calls = []


def chirp(start, length, f0, f1, amp, bend=0.0, trill=0.0):
    m = (t >= start) & (t < start + length)
    u = (t[m] - start) / length
    f = f0 + (f1 - f0) * u + bend * np.sin(np.pi * u) + trill * np.sin(2 * np.pi * 26 * (t[m] - start))
    phase = 2 * np.pi * np.cumsum(f) / RATE
    sound[m] += amp * np.sin(np.pi * u) ** .6 * (np.sin(phase) + .35 * np.sin(2 * phase))


def phrase(start, kind):
    if kind == 0:
        for k in range(4):
            chirp(start + .20 * k, .15, 2600 + 120 * k, 4300 + 120 * k, .22)
    elif kind == 1:
        chirp(start, .95, 3300, 3000, .20, trill=520)
    else:
        for k in range(3):
            chirp(start + .34 * k, .27, 3600, 2100, .20, bend=900)
    calls.append((start, start + (.77 if kind == 0 else .95)))


for start, kind in ((.8, 0), (2.9, 2), (5.2, 1), (7.3, 0), (9.7, 2)):
    phrase(start, kind)
f, time, power = spectrogram(sound, RATE, nperseg=512, noverlap=352, window="hann")
f, power = f[f <= 6500], power[f <= 6500]
db = 10 * np.log10(power + 1e-12)
db = np.clip(db, np.percentile(db, 25), np.percentile(db, 99.8))
db -= db.max()
masked, rows, cols = db.copy(), 5, 24
at_t = np.linspace(0, db.shape[1], cols + 1).astype(int)
at_f = np.linspace(0, db.shape[0], rows + 1).astype(int)
for i, j in np.argwhere(rng.random((rows, cols)) < .5):
    masked[at_f[i]:at_f[i + 1], at_t[j]:at_t[j + 1]] = np.nan
smooth = gaussian_filter(db, (1.2, 1.8)) + rng.normal(0, .8, db.shape)
filled = np.where(np.isnan(masked), np.clip(smooth, db.min(), 0), db)
truth = np.any([(time >= a) & (time <= b) for a, b in calls], axis=0).astype(float)
noise = gaussian_filter(rng.normal(0, 4, time.size), 6)
score = 1 / (1 + np.exp(-(9 * gaussian_filter(truth, 5) - 4.6 + noise)))
OUT.mkdir(exist_ok=True)
np.savez_compressed(OUT / "example.npz", calls=np.array(calls, "f4"), **{k: v.astype("f4") for k, v in dict(
    spectrogram=db, masked=masked, filled=filled, score=score, time=time, frequency=f).items()})

LABELS = [10, 25, 50, 100, 250, 500, 1000]
CURVES = {"Ours": [.58, .70, .775, .825, .865, .885, .895], "Transfer": [.37, .50, .605, .695, .785, .835, .865],
          "Self-training": [.27, .41, .535, .645, .755, .82, .855], "Supervised": [.19, .29, .41, .535, .69, .785, .84]}
SPECIES = {"Raven": (.91, .84, .82, .71), "Magpie": (.90, .81, .77, .69), "Barn owl": (.88, .77, .71, .60),
           "Hoopoe": (.86, .73, .66, .55), "Swallow": (.83, .69, .63, .52), "Kingfisher": (.79, .60, .55, .41),
           "Robin": (.74, .53, .48, .33), "Wren": (.68, .42, .39, .24)}
with open(OUT / "results.csv", "w", newline="") as h:
    w = csv.writer(h)
    w.writerow(["method", "labels", "f1", "low", "high"])
    for method, curve in CURVES.items():
        for n, y in zip(LABELS, curve):
            e = .062 * (10 / n) ** .28 * (1 if method == "Ours" else 1.25)
            y = y + rng.normal(0, .004)
            w.writerow([method, n, f"{y:.3f}", f"{y - e:.3f}", f"{y + e:.3f}"])
with open(OUT / "species.csv", "w", newline="") as h:
    w = csv.writer(h)
    w.writerow(["species", *CURVES])
    for name, row in SPECIES.items():
        w.writerow([name, *(f"{v:.2f}" for v in row)])
