# K-Medoids - clustering (programmé à la main)
# Comme K-Means mais le centre (médoïde) est un VRAI point du dataset : celui qui a la plus petite somme des
# distances aux autres points de son cluster. Plus robuste aux valeurs aberrantes qu'une moyenne.
# Travaille sur la matrice des distances D (calculée sur un échantillon).

import numpy as np

from src.mesures import SEED

NOM = 'K-Medoids'
PRINCIPE = ("Comme K-Means, mais le centre est un **vrai point** du dataset (le médoïde) : celui qui a la plus petite "
            "somme des distances aux autres points de son cluster. Plus robuste aux valeurs aberrantes.")
UTILISE_K = True
COLONNE_COUDE = 'coût'


def kmedoids(D, k, max_iter=100, nb_essais=3, seed=SEED):
    np.random.seed(seed)
    n = len(D)
    meilleur = None
    for essai in range(nb_essais):
        medoides = np.random.choice(n, k, replace=False)
        for iteration in range(max_iter):
            # chaque point va vers le médoïde le plus proche
            labels = np.argmin(D[:, medoides], axis=1)
            nouveaux = medoides.copy()
            for c in range(k):
                indices = np.where(labels == c)[0]
                if len(indices) > 0:
                    # nouveau médoïde = le point du cluster qui a la plus petite somme de distances aux autres
                    sous_matrice = D[np.ix_(indices, indices)]
                    nouveaux[c] = indices[np.argmin(sous_matrice.sum(axis=1))]
            if set(nouveaux) == set(medoides):
                break
            medoides = nouveaux
        labels = np.argmin(D[:, medoides], axis=1)
        cout = D[np.arange(n), medoides[labels]].sum()   # somme des distances au médoïde
        if meilleur is None or cout < meilleur['cout']:
            meilleur = {'labels': labels, 'medoides': medoides, 'cout': cout, 'iterations': iteration + 1}
    return meilleur


def parametres(Xs, D):
    return {}   # seulement k, choisi dans la page


def lancer(p, X, D, idx):
    res = kmedoids(D, p['k'])
    infos = {'cout': res['cout'], 'iterations': res['iterations'], 'centres': X[idx][res['medoides']]}
    return res['labels'], idx, infos


def courbe(p, Xs, D, k_max):
    lignes = []
    for k in range(1, k_max + 1):
        res = kmedoids(D, k)
        lignes.append({'k': k, 'labels': res['labels'], 'coût': res['cout']})
    return lignes


def description(p):
    return f"k = {p['k']}"


def afficher(res):
    pass
