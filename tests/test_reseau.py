import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from donnees import deformer, un_parmi_dix
from reseau import Adam, Reseau, softmax


def petit_jeu(n=12, dtype=np.float64):
    rng = np.random.default_rng(1)
    return rng.normal(size=(n, 6)).astype(dtype), np.eye(3)[rng.integers(0, 3, n)].astype(dtype)


def test_softmax_donne_des_probabilites():
    p = softmax(np.array([[1000.0, 0.0, -1000.0], [1.0, 2.0, 3.0]]))
    assert np.allclose(p.sum(axis=1), 1) and np.isfinite(p).all()


def test_gradient_identique_au_calcul_numerique():
    """La rétropropagation doit donner la même chose que (f(x+h) - f(x-h)) / 2h."""
    X, Y = petit_jeu()
    r = Reseau([6, 5, 4, 3], graine=2, dtype=np.float64)
    grads_W, grads_b = r.arriere(r.avant(X), Y)
    h = 1e-6
    for parametre, gradient in zip(r.W + r.b, grads_W + grads_b):
        for i in np.ndindex(parametre.shape):
            avant = parametre[i]
            parametre[i] = avant + h; plus = r.perte(X, Y)
            parametre[i] = avant - h; moins = r.perte(X, Y)
            parametre[i] = avant
            assert abs((plus - moins) / (2 * h) - gradient[i]) < 1e-6


def test_apprend_par_coeur_un_petit_jeu():
    X, Y = petit_jeu()
    r = Reseau([6, 32, 3], graine=0, dtype=np.float64)
    opt = Adam(r.W + r.b)
    for _ in range(400):
        gW, gb = r.arriere(r.avant(X), Y)
        opt.pas(gW + gb, 0.01)
    assert r.exactitude(X, Y.argmax(axis=1)) == 1.0


def test_sauver_puis_charger(tmp_path):
    X, _ = petit_jeu(dtype=np.float32)
    r = Reseau([6, 5, 3])
    r.sauver(tmp_path / "m.npz")
    assert np.allclose(r.avant(X)[-1], Reseau.charger(tmp_path / "m.npz").avant(X)[-1])


def test_deformer_sans_deformation_ne_change_rien():
    X = np.random.default_rng(0).random((3, 784)).astype(np.float32)
    assert np.allclose(deformer(X, np.random.default_rng(0), angle=0, zoom=0, decalage=0), X, atol=1e-5)


def test_un_parmi_dix():
    assert un_parmi_dix(np.array([3])).tolist() == [[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]]
