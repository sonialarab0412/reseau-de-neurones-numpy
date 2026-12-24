"""Chargement de MNIST et petites déformations pour rendre le réseau plus robuste."""

from pathlib import Path

import numpy as np

FICHIER = Path(__file__).parent / "donnees" / "mnist.npz"


def charger():
    """Renvoie x_train, y_train, x_test, y_test (pixels entre 0 et 1)."""
    d = np.load(FICHIER)
    normaliser = lambda x: x.astype(np.float32) / 255
    return normaliser(d["x_train"]), d["y_train"], normaliser(d["x_test"]), d["y_test"]


def un_parmi_dix(y):
    """3 devient [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]."""
    return np.eye(10, dtype=np.float32)[y]


def deformer(X, rng, angle=12, zoom=0.12, decalage=2.0):
    """Tourne, agrandit et décale chaque image au hasard (interpolation bilinéaire)."""
    n = len(X)
    a = np.deg2rad(rng.uniform(-angle, angle, n))
    z = rng.uniform(1 - zoom, 1 + zoom, n)
    dx, dy = rng.uniform(-decalage, decalage, (2, n))
    # Pour chaque pixel d'arrivée, on calcule d'où il vient dans l'image de départ.
    yy, xx = np.mgrid[0:28, 0:28].reshape(2, 1, 784) - 13.5
    c, s = (np.cos(a) / z)[:, None], (np.sin(a) / z)[:, None]
    xs = c * xx + s * yy + 13.5 - dx[:, None]
    ys = -s * xx + c * yy + 13.5 - dy[:, None]
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = (xs - x0).astype(np.float32), (ys - y0).astype(np.float32)
    lignes = np.arange(n)[:, None]

    def pixel(x, y):
        dedans = (x >= 0) & (x < 28) & (y >= 0) & (y < 28)
        return X[lignes, np.clip(y, 0, 27) * 28 + np.clip(x, 0, 27)] * dedans

    haut = pixel(x0, y0) * (1 - fx) + pixel(x0 + 1, y0) * fx
    bas = pixel(x0, y0 + 1) * (1 - fx) + pixel(x0 + 1, y0 + 1) * fx
    return (haut * (1 - fy) + bas * fy).astype(np.float32)
