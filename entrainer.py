"""Entraîne le réseau sur MNIST puis mesure son exactitude sur 10 000 images jamais vues."""

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from donnees import charger, deformer, un_parmi_dix
from reseau import Adam, Reseau


def entrainer(epoques, lot, taux, graine):
    rng = np.random.default_rng(graine)
    x_train, y_train, x_test, y_test = charger()
    # On garde 5 000 images de côté pour suivre l'entraînement sans toucher au test.
    ordre = rng.permutation(len(x_train))
    x_val, y_val = x_train[ordre[:5000]], y_train[ordre[:5000]]
    x_train, y_train = x_train[ordre[5000:]], y_train[ordre[5000:]]

    reseau = Reseau([784, 128, 64, 10], graine)
    optimiseur = Adam(reseau.W + reseau.b)
    pas_total = epoques * int(np.ceil(len(x_train) / lot))
    historique, pas = [], 0
    for epoque in range(1, epoques + 1):
        debut = time.time()
        for lots in np.array_split(rng.permutation(len(x_train)), pas_total // epoques):
            X, Y = deformer(x_train[lots], rng), un_parmi_dix(y_train[lots])
            grads_W, grads_b = reseau.arriere(reseau.avant(X), Y)
            pas += 1
            taux_actuel = taux * 0.5 * (1 + np.cos(np.pi * pas / pas_total))  # baisse en douceur
            optimiseur.pas(grads_W + grads_b, taux_actuel)
        val = reseau.exactitude(x_val, y_val)
        perte = reseau.perte(x_val, un_parmi_dix(y_val))
        historique.append({"epoque": epoque, "perte_validation": round(perte, 4), "exactitude_validation": val})
        print(f"époque {epoque:2d}  perte {perte:.4f}  validation {val:.2%}  ({time.time() - debut:.0f} s)", flush=True)

    return reseau, historique, (x_test, y_test)


def figures(reseau, historique, x_test, y_test):
    epoques = [h["epoque"] for h in historique]
    fig, axe = plt.subplots(figsize=(7, 4))
    axe.plot(epoques, [100 * h["exactitude_validation"] for h in historique], color="#0B57D0", lw=2)
    axe.set(xlabel="Époque", ylabel="Exactitude (%)", title="Exactitude sur la validation")
    axe.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("images/apprentissage.png", dpi=130); plt.close(fig)

    pred = reseau.predire(x_test)
    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (y_test, pred), 1)
    fig, axe = plt.subplots(figsize=(5.4, 5))
    axe.imshow(np.where(np.eye(10, dtype=bool), 0, confusion), cmap="Greys")
    for i in range(10):
        for j in range(10):
            if confusion[i, j]:
                axe.text(j, i, confusion[i, j], ha="center", va="center", fontsize=8, color="white" if i != j and confusion[i, j] > 4 else "black")
    axe.set(xticks=range(10), yticks=range(10), xlabel="Chiffre prédit", ylabel="Vrai chiffre", title="Erreurs sur le test")
    fig.tight_layout(); fig.savefig("images/confusion.png", dpi=130); plt.close(fig)

    ratees = np.flatnonzero(pred != y_test)[:12]
    fig, axes = plt.subplots(2, 6, figsize=(8, 3.1))
    for axe, k in zip(axes.flat, ratees):
        axe.imshow(x_test[k].reshape(28, 28), cmap="gray_r"); axe.axis("off")
        axe.set_title(f"vrai {y_test[k]}, lu {pred[k]}", fontsize=9)
    fig.tight_layout(); fig.savefig("images/erreurs.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--epoques", type=int, default=30)
    a.add_argument("--lot", type=int, default=128)
    a.add_argument("--taux", type=float, default=0.002)
    a.add_argument("--graine", type=int, default=0)
    args = a.parse_args()
    reseau, historique, (x_test, y_test) = entrainer(args.epoques, args.lot, args.taux, args.graine)
    test = reseau.exactitude(x_test, y_test)
    print(f"exactitude sur le test : {test:.2%}")
    reseau.sauver("modele.npz")
    figures(reseau, historique, x_test, y_test)
    parametres = sum(w.size for w in reseau.W) + sum(b.size for b in reseau.b)
    json.dump({"exactitude_test": test, "parametres": parametres, "historique": historique},
              open("resultats.json", "w"), indent=2, ensure_ascii=False)
