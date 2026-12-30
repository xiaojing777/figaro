"""The brain of a mouse and its sections, computed from the open Allen atlas (CCFv3, 100 um): brain.png, sections.npz."""
import sys
import numpy as np
import tifffile
from matplotlib.image import imsave
from scipy import ndimage as nd

A = sys.argv[1]                                                      # the folder allen_mouse_100um_v1.2
ann, ref = tifffile.imread(A + "/annotation.tiff"), tifffile.imread(A + "/reference.tiff").astype(float)
cuts = [30, 45, 60, 75, 90, 105]                                     # sections, in 100 um from the front
print(ann.shape)                                                     # front > back, top > bottom, right > left
np.savez_compressed("sections.npz", cuts=cuts, image=np.array([ref[i] * (ann[i] > 0) for i in cuts]) / np.percentile(ref, 99.7))

v = np.pad(nd.gaussian_filter((ann > 0).astype(float), 0.7), 8)
az, el, S = np.radians(35), np.radians(28), 5                        # seen from the side, the front and above
f = np.array([-np.cos(az) * 0 - np.sin(az), 0, np.cos(az)])          # from the eye into the brain, before tilting
view = np.array([-np.sin(az) * -1 * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
right = np.array([np.cos(az), 0, -np.sin(az)])
down = np.cross(view, right); down *= np.sign(down[1])
n, m, mid = 170, 130, np.array(v.shape) / 2
u, w = np.meshgrid(np.arange(-n / 2, n / 2, 1 / S), np.arange(-m / 2, m / 2, 1 / S))
base = mid[:, None, None] + right[:, None, None] * u + down[:, None, None] * w
hit, depth = np.zeros(u.shape, bool), np.zeros(u.shape)
for t in np.arange(-110, 110, 0.25):
    new = ~hit & (nd.map_coordinates(v, base + view[:, None, None] * t, order=1) > 0.5)
    depth[new], hit = t, hit | new
p = base + view[:, None, None] * depth
g = np.array([nd.map_coordinates(nd.gaussian_filter(v, 1.3, order=[int(k == i) for k in range(3)]), p, order=1) for i in range(3)])
g = -g / (np.linalg.norm(g, axis=0) + 1e-9)
light = -view + -0.7 * down - 0.4 * right; light /= np.linalg.norm(light)
shade = np.clip((g * light[:, None, None]).sum(0), 0, 1)
tone = 0.52 + 0.48 * shade
rgb = np.array([0.93, 0.80, 0.78])[None, None] * tone[..., None]
cut = np.min([abs(p[0] - 8 - i) for i in cuts], axis=0) < 0.45       # where the knife goes
rgb[cut] = rgb[cut] * 0.55
rim = hit & ~nd.binary_erosion(hit, iterations=3)
rgb[rim] = (0.45, 0.33, 0.33)
out = np.dstack([rgb, nd.gaussian_filter(hit.astype(float), 0.8)])
ys, xs = np.where(hit)
imsave("brain.png", np.clip(out[ys.min() - 2:ys.max() + 3, xs.min() - 2:xs.max() + 3], 0, 1))
