"""The synthetic data of this example: one computed microscope photograph, and counts that were made up. Needs scipy.

    python make_data.py                writes data/section.npz, data/agreement.csv and data/density.csv
"""
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

OUT = Path(__file__).resolve().parent / "data"
H, W = 600, 900                                                        # one micrometer per pixel
rng = np.random.default_rng(11)
yy, xx = np.mgrid[:H, :W]
light, found, kind, places = np.zeros((H, W)), np.zeros((H, W), int), [], []


def free(x, y, gap):
    return 14 < x < W - 14 and 14 < y < H - 14 and all((x - a) ** 2 + (y - b) ** 2 > max(gap, g) ** 2 for a, b, g in places)


def thread(x, y, angle, length, width, start, end, wiggle, number=0):
    """A thin process of a cell that starts at x, y. Returns the points on it."""
    points = []
    for s in np.arange(0, length, 0.5):
        angle += rng.normal(0, wiggle)
        x, y = x + 0.5 * np.cos(angle), y + 0.5 * np.sin(angle)
        i, j = int(round(y)), int(round(x))
        if not (3 <= i < H - 4 and 3 <= j < W - 4):
            break
        spot = np.exp(-((yy[i - 3:i + 4, j - 3:j + 4] - y) ** 2 + (xx[i - 3:i + 4, j - 3:j + 4] - x) ** 2) / (2 * width ** 2))
        light[i - 3:i + 4, j - 3:j + 4] = np.maximum(light[i - 3:i + 4, j - 3:j + 4], spot * (start + (end - start) * s / length))
        if number:
            found[i - 1:i + 2, j - 1:j + 2] = number
        points.append((x, y, angle))
    return points


def neuron(x, y, angle, glow, process=0):
    kind.append("neuron")
    a, b = rng.uniform(8, 10.5), rng.uniform(5.8, 7.4)
    u = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)
    v = -(xx - x) * np.sin(angle) + (yy - y) * np.cos(angle)
    r = np.hypot(u / a, v / (b * (1 - 0.22 * np.clip(u / a, -1, 1))))
    body = glow / (1 + np.exp(np.clip((r - 1) * 9, None, 99))) * (1 - 0.5 * np.exp(-(r / 0.42) ** 2))
    np.maximum(light, body, out=light)
    found[r < 1.04] = len(kind)
    if process:
        thread(x + a * np.cos(angle), y + a * np.sin(angle), angle, process, 0.95, 0.42 * glow, 0.10, 0.018)


def microglia(x, y):
    kind.append("microglia")
    glow, n = rng.uniform(0.8, 1), len(kind)
    r = np.hypot(xx - x, yy - y) / rng.uniform(4, 5)
    np.maximum(light, glow / (1 + np.exp(np.clip((r - 1) * 7, None, 99))), out=light)
    found[r < 1.1] = n
    first = rng.uniform(0, 2 * np.pi)
    arms = rng.integers(4, 7)
    for i in range(arms):
        points = thread(x, y, first + 2 * np.pi * i / arms + rng.normal(0, 0.2), rng.uniform(17, 27), 0.9, 0.8 * glow, 0.3, 0.09, n)
        for k in rng.integers(len(points) // 3, max(len(points) - 4, len(points) // 3 + 1), 2):
            px, py, angle = points[k]
            thread(px, py, angle + rng.choice([-1, 1]) * rng.uniform(0.6, 1), rng.uniform(6, 11), 0.8, 0.55 * glow, 0.2, 0.09, n)


# the dense, bent layer of the hippocampus, whose cells all send a process to its inner side
u = np.linspace(0, 1, 4000)
bx, by = 110 + 690 * u, 430 - 330 * np.sin(np.pi * u) ** 0.8 + 60 * u
for k in rng.permutation(4000)[:2600]:
    t = np.arctan2(*(np.array([by, bx])[:, min(k + 20, 3999)] - np.array([by, bx])[:, max(k - 20, 0)]))
    off = rng.normal(0, 13)
    x, y = bx[k] - off * np.sin(t), by[k] + off * np.cos(t)
    if free(x, y, 15.5):
        places.append((x, y, 15.5))
        neuron(x, y, t + np.pi / 2 + rng.normal(0, 0.12), rng.uniform(0.6, 1), rng.uniform(60, 130))
# single cells everywhere else
for make, number, gap in ((microglia, 46, 47), (neuron, 58, 27)):
    n = 0
    while n < number:
        x, y = rng.uniform(16, W - 16), rng.uniform(16, H - 16)
        if free(x, y, gap):
            places.append((x, y, gap * 0.6))
            make(x, y) if make is microglia else neuron(x, y, rng.uniform(0, 2 * np.pi), rng.uniform(0.45, 0.85))
            n += 1

floor = 0.03 + 0.05 * gaussian_filter(rng.normal(size=(H, W)), 45) * 45 + 0.35 * gaussian_filter(light, 20)
image = np.clip(gaussian_filter(light, 0.8) * 0.9 + np.clip(floor, 0, None), 0, None)
image = np.clip(rng.poisson(image * 160) / 160 + rng.normal(0, 0.012, (H, W)), 0, 1)

OUT.mkdir(exist_ok=True)
np.savez_compressed(OUT / "section.npz", image=image.astype("float16"), found=found.astype("int16"), kind=np.array(kind),
                    micrometers_per_pixel=1.0)

with open(OUT / "agreement.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["photograph", "expert", "network"])
    for i in range(80):
        n = rng.uniform(np.sqrt(20), np.sqrt(420)) ** 2
        w.writerow([i + 1, round(n), max(0, round(n * rng.normal(1.0, 0.045) + rng.normal(0, 3)))])

with open(OUT / "density.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mouse", "age", "region", "microglia", "neurons"])
    level = {"Cortex": (64, 90, 1480), "Hippocampus": (76, 121, 1900), "Thalamus": (68, 93, 1130), "Cerebellum": (46, 67, 2350)}
    for g, age in enumerate(("young", "old")):
        for m in range(10):
            own = rng.normal(0, 3.5)
            for region, values in level.items():
                w.writerow([f"{age[0]}{m + 1}", age, region, round(values[g] + own + rng.normal(0, 5), 1),
                            round(values[2] * rng.normal(1, 0.055))])
