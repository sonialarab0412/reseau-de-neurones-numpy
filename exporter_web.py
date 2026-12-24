"""Prépare le modèle pour la démo dans le navigateur : poids arrondis sur 8 bits, écrits dans web/modele.js."""

import base64
import json

import numpy as np

from donnees import charger
from reseau import Reseau


def arrondir(M):
    """Chaque poids devient un entier entre -127 et 127, multiplié par une échelle commune."""
    echelle = float(np.abs(M).max()) / 127
    return np.round(M / echelle).astype(np.int8), echelle


if __name__ == "__main__":
    reseau = Reseau.charger("modele.npz")
    _, _, x_test, y_test = charger()
    avant = reseau.exactitude(x_test, y_test)

    couches = []
    for i, (W, b) in enumerate(zip(reseau.W, reseau.b)):
        entiers, echelle = arrondir(W)
        reseau.W[i] = entiers.astype(np.float32) * echelle  # pour mesurer ce que l'arrondi fait perdre
        couches.append({
            "entrees": W.shape[0],
            "sorties": W.shape[1],
            "echelle": echelle,
            "poids": base64.b64encode(entiers.tobytes()).decode(),
            "biais": [round(float(x), 5) for x in b],
        })
    apres = reseau.exactitude(x_test, y_test)

    texte = "window.MODELE = " + json.dumps(couches) + ";\n"
    open("web/modele.js", "w").write(texte)
    print(f"exactitude avec les poids d'origine : {avant:.2%}")
    print(f"exactitude avec les poids sur 8 bits : {apres:.2%}")
    print(f"taille : {len(texte) / 1024:.0f} Ko")
