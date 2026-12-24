# Réseau de neurones avec NumPy

Un réseau de neurones qui reconnaît les chiffres manuscrits, écrit sans PyTorch ni TensorFlow.
Tout le calcul est visible : la propagation avant, la rétropropagation et l'optimiseur Adam tiennent dans [`reseau.py`](reseau.py), avec NumPy seulement.

**Résultat : 98,90 % de bonnes réponses sur les 10 000 images de test de MNIST**, que le réseau n'a jamais vues.

![Exemples d'images mal lues](images/erreurs.png)

*Les 12 premières erreurs du test. Certaines sont difficiles même pour un humain.*

## Comment ça marche

L'image fait 28 × 28 pixels, soit 784 nombres. Ils traversent deux couches cachées de 128 et 64 neurones (ReLU), puis une couche de 10 sorties (softmax) : une probabilité par chiffre. Le réseau a 109 386 paramètres.

Pendant l'entraînement, chaque image est un peu tournée, agrandie et décalée au hasard. Le réseau ne revoit donc jamais exactement la même image et retient moins par cœur.

| Fichier | Rôle |
| --- | --- |
| `reseau.py` | le réseau, la rétropropagation et Adam |
| `donnees.py` | chargement de MNIST et déformations |
| `entrainer.py` | entraînement, mesure sur le test, graphiques |
| `exporter_web.py` | poids arrondis sur 8 bits pour la démo |
| `web/` | démo : dessine un chiffre, le réseau le lit dans le navigateur |
| `tests/` | dont une vérification du gradient par différences finies |

## Lancer le projet

```bash
pip install -r requirements.txt
python entrainer.py        # environ 2 minutes sur un ordinateur ordinaire
python -m pytest           # 6 tests
python exporter_web.py     # met à jour la démo
```

Pour la démo, ouvre `web/index.html` dans un navigateur, ou essaie-la directement sur [mon portfolio](https://sonialarab0412.github.io).

## Ce que montrent les résultats

![Matrice de confusion](images/confusion.png)

- La confusion la plus fréquente est entre 4 et 9 : 18 erreurs sur 110.
- Sur la validation, l'exactitude ne monte presque plus après la vingtième époque.
- Arrondir les poids sur 8 bits réduit le fichier à 144 Ko et ne coûte que 0,02 point (98,88 %).

## Limites

Un réseau convolutif ferait mieux (plus de 99,5 % sur MNIST), parce qu'il tient compte de la position des pixels voisins. Ici, chaque pixel est une entrée comme une autre. Et un chiffre dessiné à la souris ne ressemble pas toujours à ceux de MNIST : la démo peut se tromper.

## Sources

Données : MNIST (Y. LeCun, C. Cortes, C. Burges). Optimiseur : Kingma et Ba, *Adam: A Method for Stochastic Optimization*, 2015.
