# K-Means - clustering (programmé à la main)
# 1. on choisit k points au hasard comme centres
# 2. chaque point va dans le cluster du centre le plus proche
# 3. chaque centre devient la moyenne des points de son cluster
# 4. on recommence 2 et 3 jusqu'à ce que les centres ne bougent plus
# Objectif : minimiser l'inertie (somme des distances au carré entre chaque point et son centre).

import numpy as np

from src.mesures import SEED
from src.clustering_calculs import distances_carrees

NOM = 'K-Means'
PRINCIPE = ("On choisit **k** centres au hasard, chaque point va vers le centre le plus proche, puis chaque centre "
            "devient la **moyenne** de ses points. On répète jusqu'à ce que les centres ne bougent plus. "
            "Objectif : minimiser l'**inertie** (somme des distances au carré au centre).")
UTILISE_K = True             # l'utilisateur choisit le nombre de clusters k
COLONNE_COUDE = 'inertie'    # mesure utilisée pour la méthode du coude


def kmeans(X, k, max_iter=100, nb_essais=5, seed=SEED):
    # On fait plusieurs essais (centres de départ différents) et on garde le meilleur (inertie la plus petite).
    np.random.seed(seed)
    n = len(X)
    meilleur = None
    for essai in range(nb_essais):
        centres = X[np.random.choice(n, k, replace=False)].copy()
        for iteration in range(max_iter):
            labels = np.argmin(distances_carrees(X, centres), axis=1)
            nouveaux = centres.copy()
            for c in range(k):
                points = X[labels == c]
                if len(points) > 0:
                    nouveaux[c] = points.mean(axis=0)
                else:
                    nouveaux[c] = X[np.random.randint(n)]   # cluster vide : nouveau centre au hasard
            if np.allclose(nouveaux, centres):
                break
            centres = nouveaux
        labels = np.argmin(distances_carrees(X, centres), axis=1)
        # inertie = somme des distances au carré entre chaque point et son centre
        inertie = distances_carrees(X, centres)[np.arange(n), labels].sum()
        if meilleur is None or inertie < meilleur['inertie']:
            meilleur = {'labels': labels, 'centres': centres, 'inertie': inertie, 'iterations': iteration + 1}
    return meilleur


def parametres(Xs, D):
    return {}   # seulement k, choisi dans la page


def lancer(p, X, D, idx):
    # K-Means utilise TOUTES les lignes (pas besoin de la matrice des distances)
    res = kmeans(X, p['k'])
    infos = {'inertie': res['inertie'], 'iterations': res['iterations'], 'centres': res['centres']}
    return res['labels'], np.arange(len(X)), infos


def courbe(p, Xs, D, k_max):
    # pour la méthode du coude : inertie pour k = 1 ... k_max (sur l'échantillon)
    lignes = []
    for k in range(1, k_max + 1):
        res = kmeans(Xs, k)
        lignes.append({'k': k, 'labels': res['labels'], 'inertie': res['inertie']})
    return lignes


def description(p):
    return f"k = {p['k']}"


def afficher(res):
    pass
