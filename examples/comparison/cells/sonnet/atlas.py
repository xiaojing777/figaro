"""Mouse brain surface and three coronal sections from the Allen Mouse Brain Common Coordinate Framework (CCFv3, 100 um)."""
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from scipy import ndimage
from skimage import measure

HERE = Path(__file__).resolve().parent
raw = (HERE / "annotation_100.nrrd").read_bytes()
head, body = raw.split(b"\n\n", 1)
meta = dict(l.split(": ", 1) for l in head.decode().splitlines() if ": " in l)
kind = {"unsigned int": "<u4", "uint32": "<u4"}[meta["type"]]
vol = np.frombuffer(gzip.decompress(body), kind).reshape([int(v) for v in meta["sizes"].split()], order="F")  # AP, DV, ML

# surface, seen from above, the side and the front
v, f, _, _ = measure.marching_cubes(ndimage.gaussian_filter((vol > 0).astype(float), 0.8), 0.5)
p = np.c_[v[:, 2], -v[:, 1], -v[:, 0]]                       # x right, y up, z towards the nose
p -= p.mean(0)
def turn(a, i, j):
    m = np.eye(3); m[i, i] = m[j, j] = np.cos(a); m[i, j] = -np.sin(a); m[j, i] = np.sin(a); return m
p = p @ turn(np.radians(-62), 0, 2).T @ turn(np.radians(48), 1, 2).T
t = p[f]
n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
if (n[:, 2] * t[:, :, 2].mean(1)).sum() < 0:
    n = -n
light = np.array([-0.4, 0.6, 0.7]); light /= np.linalg.norm(light)
shade = 0.55 + 0.42 * np.clip(n @ light, 0, 1)
order = np.argsort(t[:, :, 2].mean(1))
col = np.clip(shade[:, None] * np.array([0.93, 0.87, 0.86]), 0, 1)[order]
lo, hi = p.min(0), p.max(0)
fig = plt.figure(figsize=((hi - lo)[0] / 25, (hi - lo)[1] / 25))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
ax.add_collection(PolyCollection(t[order, :, :2], facecolors=col, edgecolors=col, linewidths=0.2))
fig.savefig(HERE / "icons" / "brain.png", dpi=600, transparent=True)

# coronal sections: tissue in one tint, borders of the large structures as lines
sections = []
for ap in (88, 68, 45):
    s = ndimage.zoom(vol[ap].astype(np.int64), 6, order=0)
    edge = (ndimage.maximum_filter(s, 4) != ndimage.minimum_filter(s, 4))
    img = np.ones(s.shape + (3,))
    img[s > 0] = (0.93, 0.87, 0.86)
    img[edge] = (0.62, 0.52, 0.52)
    sections.append(img)
np.savez_compressed(HERE / "atlas.npz", sections=np.array(sections))
