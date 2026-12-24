"""Un réseau de neurones entièrement connecté, écrit avec NumPy seulement."""

import numpy as np


def softmax(z):
    """Transforme des scores en probabilités (la somme de chaque ligne vaut 1)."""
    e = np.exp(z - z.max(axis=1, keepdims=True))  # on retire le max pour éviter les débordements
    return e / e.sum(axis=1, keepdims=True)


class Reseau:
    """Exemple : Reseau([784, 128, 64, 10]) a deux couches cachées de 128 et 64 neurones."""

    def __init__(self, tailles, graine=0, dtype=np.float32):
        rng = np.random.default_rng(graine)
        self.tailles = list(tailles)
        paires = list(zip(tailles[:-1], tailles[1:]))
        # Initialisation de He : la variance 2/entrées convient bien à ReLU.
        self.W = [rng.normal(0, np.sqrt(2 / e), (e, s)).astype(dtype) for e, s in paires]
        self.b = [np.zeros(s, dtype) for _, s in paires]

    def avant(self, X):
        """Propagation avant : renvoie les activations de toutes les couches."""
        activations = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = activations[-1] @ W + b
            derniere = i == len(self.W) - 1
            activations.append(softmax(z) if derniere else np.maximum(z, 0))  # ReLU
        return activations

    def arriere(self, activations, Y):
        """Rétropropagation : gradient de l'entropie croisée pour chaque W et chaque b."""
        grads_W, grads_b = [], []
        # Avec softmax + entropie croisée, l'erreur de la dernière couche est simplement p - y.
        delta = (activations[-1] - Y) / len(Y)
        for i in reversed(range(len(self.W))):
            grads_W.insert(0, activations[i].T @ delta)
            grads_b.insert(0, delta.sum(axis=0))
            if i > 0:
                # Règle de la chaîne ; la dérivée de ReLU vaut 1 si le neurone est actif, 0 sinon.
                delta = (delta @ self.W[i].T) * (activations[i] > 0)
        return grads_W, grads_b

    def perte(self, X, Y):
        """Entropie croisée moyenne."""
        p = self.avant(X)[-1]
        return float(-np.mean(np.sum(Y * np.log(p + 1e-12), axis=1)))

    def predire(self, X):
        return self.avant(X)[-1].argmax(axis=1)

    def exactitude(self, X, y):
        return float((self.predire(X) == y).mean())

    def sauver(self, chemin):
        poids = {f"W{i}": W for i, W in enumerate(self.W)}
        biais = {f"b{i}": b for i, b in enumerate(self.b)}
        np.savez_compressed(chemin, tailles=self.tailles, **poids, **biais)

    @classmethod
    def charger(cls, chemin):
        d = np.load(chemin)
        r = cls(d["tailles"].tolist())
        r.W = [d[f"W{i}"] for i in range(len(r.W))]
        r.b = [d[f"b{i}"] for i in range(len(r.b))]
        return r


class Adam:
    """Descente de gradient avec un pas adapté à chaque poids (Kingma et Ba, 2015)."""

    def __init__(self, parametres, beta1=0.9, beta2=0.999):
        self.p = parametres
        self.m = [np.zeros_like(x) for x in parametres]
        self.v = [np.zeros_like(x) for x in parametres]
        self.b1, self.b2, self.t = beta1, beta2, 0

    def pas(self, gradients, taux):
        self.t += 1
        for p, m, v, g in zip(self.p, self.m, self.v, gradients):
            m += (1 - self.b1) * (g - m)
            v += (1 - self.b2) * (g * g - v)
            m_corr = m / (1 - self.b1**self.t)
            v_corr = v / (1 - self.b2**self.t)
            p -= taux * m_corr / (np.sqrt(v_corr) + 1e-8)
