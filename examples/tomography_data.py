"""The data of the worked example: a chest phantom from few X-ray views, by three textbook methods. Needs scipy.

    python tomography_data.py                writes tomography.npz, in about 15 seconds
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.ndimage import rotate
from scipy.sparse import coo_matrix

N = 96
yy, xx = np.mgrid[-1:1:N * 1j, -1:1:N * 1j]


def ellipse(x, y, a, b, deg):
    t = np.deg2rad(deg)
    u, v = (xx - x) * np.cos(t) + (yy - y) * np.sin(t), -(xx - x) * np.sin(t) + (yy - y) * np.cos(t)
    return (u / a) ** 2 + (v / b) ** 2 <= 1


def slice_at(k=1.0, h=1.0):
    """A slice of the chest. k: the size of the lungs. h: the size of the heart."""
    body = ellipse(0, 0, .80 + .06 * k, .58 + .06 * k, 0)
    lungs = ellipse(-.40, -.02, .29 * k, .42 * k, 12) | ellipse(.42, -.02, .27 * k, .40 * k, -12)
    heart = ellipse(-.07, .10, .20 * h, .25 * h, 35) if h else np.zeros_like(body)
    spine, ribs = ellipse(0, -.44, .11, .11, 0), np.zeros_like(body)
    for a in np.linspace(20, 340, 11):
        t = np.deg2rad(a)
        ribs |= ellipse((.70 + .06 * k) * np.cos(t), (.49 + .06 * k) * np.sin(t), .055, .035, a + 90)
    nodule = ellipse(.45, .10, .06, .06, 0) if k == 1 else np.zeros_like(body)
    x = np.zeros((N, N))
    for m, v in ((body, .42), (lungs, .10), (heart, .55), (spine, 1.), (ribs, .95), (nodule, .60)):
        x[m] = v
    return x, body, lungs, heart, spine, ribs, nodule


x0, body, lungs, heart, spine, ribs, nodule = slice_at()
stack = np.stack([slice_at(k, h)[0] for k, h in ((.55, 0), (.8, .5), (1, 1), (.95, .9), (.7, .4))])
tissue = {"Bone": spine | ribs, "Heart": heart & ~lungs, "Lung": lungs & ~nodule, "Nodule": nodule,
          "Muscle": body & ~(lungs | heart | spine | ribs | nodule)}


def matrix(angles):
    """Parallel beams, each pixel split between the two nearest detector cells."""
    rows, cols, vals = [], [], []
    c = np.arange(N) - (N - 1) / 2
    X, Y = np.meshgrid(c, c)
    for i, t in enumerate(angles):
        s = X * np.cos(t) + Y * np.sin(t) + (N - 1) / 2
        lo = np.floor(s).astype(int)
        for k, w in ((lo, 1 - (s - lo)), (lo + 1, s - lo)):
            ok = (k >= 0) & (k < N)
            rows.append((i * N + k)[ok])
            cols.append(np.arange(N * N).reshape(N, N)[ok])
            vals.append(w[ok])
    where = np.concatenate(rows), np.concatenate(cols)
    return coo_matrix((np.concatenate(vals), where), (len(angles) * N, N * N)).tocsr()


def fbp(A, b, n):
    k = np.fft.fftfreq(4 * N, 1 / (4 * N))                      # the ramp filter, from its kernel, with zero padding
    h = np.where(k == 0, .25, np.where(k % 2 == 1, -1 / (np.pi * np.where(k == 0, 1, k)) ** 2, 0))
    q = np.fft.ifft(np.fft.fft(b.reshape(n, N), 4 * N, axis=1) * np.real(np.fft.fft(h)), axis=1).real[:, :N]
    return (A.T @ q.ravel()).reshape(N, N) * np.pi / n


def sirt(A, b, it=150):
    R, C = 1 / np.maximum(A.sum(1).A1, 1e-6), 1 / np.maximum(A.sum(0).A1, 1e-6)
    x = np.zeros(N * N)
    for _ in range(it):
        x = np.maximum(x + C * (A.T @ (R * (b - A @ x))), 0)
    return x.reshape(N, N)


def tv(A, b, lam, it=500):
    """min |Ax-b|^2/2 + lam TV(x), x >= 0, by the primal dual method of Chambolle and Pock."""
    v = np.random.default_rng(0).random(N * N)
    for _ in range(20):
        v = A.T @ (A @ v)
        L = np.linalg.norm(v)
        v /= L
    s = t = 1 / np.sqrt(L + 8)
    x = xb = np.zeros((N, N))
    p, q = np.zeros_like(b), np.zeros((2, N, N))
    for _ in range(it):
        p = (p + s * (A @ xb.ravel() - b)) / (1 + s)
        g = np.stack([np.diff(xb, axis=0, append=xb[-1:]), np.diff(xb, axis=1, append=xb[:, -1:])])
        q = q + s * g
        q /= np.maximum(1, np.sqrt((q ** 2).sum(0)) / lam)
        div = np.diff(q[0], axis=0, prepend=0) + np.diff(q[1], axis=1, prepend=0)
        new = np.maximum(x - t * ((A.T @ p).reshape(N, N) - div), 0)
        x, xb = new, 2 * new - x
    return x


def error(x, m=None):
    m = np.ones_like(body) if m is None else m
    return 100 * np.sqrt(((x - x0)[m] ** 2).mean() / (x0[m] ** 2).mean())


views = [8, 12, 16, 24, 32, 48, 64, 96]


def study(j):
    n, out, keep = views[j], np.zeros((3, 5)), {}
    A = matrix(np.arange(n) * np.pi / n)
    clean = A @ x0.ravel()
    for seed in range(5):
        b = clean + np.random.default_rng(100 * j + seed).normal(0, .01 * clean.max(), clean.size)
        r = fbp(A, b, n), sirt(A, b), tv(A, b, .35)
        out[:, seed] = [error(x) for x in r]
        if n == 16:
            keep.setdefault("T", []).append([[error(x, m) for m in tissue.values()] for x in r])
            if seed == 0:
                keep.update(sino=b.reshape(n, N), fbp=r[0], sirt=r[1], tv=r[2])
    return out, keep


if __name__ == "__main__":
    with get_context("fork").Pool(4) as pool:
        done = pool.map(study, range(len(views)), chunksize=1)
    errors, keep = np.stack([d[0] for d in done], 1), done[views.index(16)][1]
    by_tissue = np.array(keep.pop("T")).mean(0)
    np.savez_compressed(
        Path(__file__).with_name("tomography.npz"), stack=(255 * stack).astype("u1"), views=views,
        error=errors.astype("f4"), tissue=list(tissue), by_tissue=by_tissue.astype("f4"),
        **{k: v.astype("f4") for k, v in keep.items()})
