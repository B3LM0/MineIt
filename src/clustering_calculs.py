# Outils communs à tous les algorithmes de clustering, programmés à la main :
# distances, échantillon, silhouette, ACP, méthode du coude, graphe k-distance, pureté.
# Les algorithmes eux-mêmes sont dans src/algorithmes/ (kmeans.py, kmedoids.py, dbscan.py, agnes.py, diana.py).

import numpy as np
import pandas as pd

from src.mesures import SEED


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------
def distances_carrees(X, centres):
    # distance euclidienne au carré entre chaque point et chaque centre
    # on utilise ||x - c||² = ||x||² + ||c||² - 2 x.c (beaucoup moins de mémoire qu'une double boucle)
    d = (X ** 2).sum(axis=1)[:, None] + (centres ** 2).sum(axis=1)[None, :] - 2 * X @ centres.T
    return np.maximum(d, 0)


def matrice_distances(X):
    # matrice n x n des distances euclidiennes entre tous les points
    return np.sqrt(distances_carrees(X, X))


def echantillon(n, taille_max, seed=SEED):
    # indices d'un échantillon aléatoire (tous les indices si n est assez petit)
    if n <= taille_max:
        return np.arange(n)
    np.random.seed(seed)
    return np.sort(np.random.choice(n, taille_max, replace=False))


# ---------------------------------------------------------------------------
# Silhouette
# ---------------------------------------------------------------------------
def silhouette_par_point(D, labels):
    # pour chaque point i :
    #   a(i) = distance moyenne aux autres points de SON cluster
    #   b(i) = distance moyenne aux points du cluster voisin le plus proche
    #   s(i) = (b - a) / max(a, b)   entre -1 (mal classé) et 1 (très bien classé)
    # les points de bruit de DBSCAN (label -1) ne sont pas comptés
    labels = np.array(labels)
    clusters = [c for c in np.unique(labels) if c != -1]
    s = np.full(len(labels), np.nan)
    if len(clusters) < 2:
        return s

    # moyenne des distances de chaque point vers chaque cluster
    moyennes = np.zeros((len(labels), len(clusters)))
    tailles = np.zeros(len(clusters))
    for j in range(len(clusters)):
        membres = labels == clusters[j]
        tailles[j] = membres.sum()
        moyennes[:, j] = D[:, membres].mean(axis=1)

    for i in range(len(labels)):
        if labels[i] == -1:
            continue
        j = clusters.index(labels[i])
        if tailles[j] == 1:
            s[i] = 0
            continue
        a = moyennes[i, j] * tailles[j] / (tailles[j] - 1)   # on enlève la distance à lui-même (0)
        autres = [moyennes[i, x] for x in range(len(clusters)) if x != j]
        b = min(autres)
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0
    return s


# ---------------------------------------------------------------------------
# ACP (Analyse en Composantes Principales) pour la projection en 2D
# ---------------------------------------------------------------------------
def acp_2d(X):
    # 1. centrer les données  2. matrice de covariance  3. vecteurs propres (directions de plus grande variance)
    moyenne = X.mean(axis=0)
    Xc = X - moyenne
    covariance = Xc.T @ Xc / (len(X) - 1)
    valeurs, vecteurs = np.linalg.eigh(covariance)
    ordre = np.argsort(valeurs)[::-1]        # de la plus grande variance à la plus petite
    valeurs = valeurs[ordre]
    vecteurs = vecteurs[:, ordre]
    nb = min(2, X.shape[1])
    projection = Xc @ vecteurs[:, :nb]
    if nb == 1:
        projection = np.column_stack([projection, np.zeros(len(X))])
    variance_expliquee = valeurs / valeurs.sum() if valeurs.sum() > 0 else valeurs
    return projection, variance_expliquee[:2], moyenne, vecteurs[:, :nb]


# ---------------------------------------------------------------------------
# Aides pour choisir les paramètres
# ---------------------------------------------------------------------------
def point_du_coude(x, y):
    # "coude" d'une courbe : le point le plus éloigné de la droite qui relie le premier et le dernier point
    # renvoie la POSITION de ce point dans la liste (on lit ensuite x[position] ou y[position])
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    if len(x) < 3:
        return 0
    xn = (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else x
    yn = (y - y.min()) / (y.max() - y.min()) if y.max() > y.min() else y
    x1, y1, x2, y2 = xn[0], yn[0], xn[-1], yn[-1]
    distances = np.abs((y2 - y1) * xn - (x2 - x1) * yn + x2 * y1 - y2 * x1) / np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)
    return int(np.argmax(distances))


def k_distances(D, min_points):
    # pour chaque point : distance à son (min_points - 1)-ième voisin le plus proche (sans compter lui-même)
    # triées par ordre croissant, le coude de la courbe donne une bonne valeur pour eps (DBSCAN)
    tri = np.sort(D, axis=1)
    k = min(min_points - 1, D.shape[1] - 1)
    return np.sort(tri[:, k])


def purete(labels, classes):
    # pour chaque cluster on compte la classe majoritaire ; pureté = total de ces maxima / nombre de points
    tableau = pd.crosstab(pd.Series(labels, name='cluster'), pd.Series(classes, name='classe réelle'))
    if -1 in tableau.index:
        tableau = tableau.drop(index=-1)
    if tableau.values.sum() == 0:
        return np.nan, tableau   # aucun cluster (que du bruit) : pureté non calculable
    return tableau.max(axis=1).sum() / tableau.values.sum(), tableau
