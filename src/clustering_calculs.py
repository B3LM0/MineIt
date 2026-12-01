# Algorithmes de clustering et mesures programmés à la main
# (K-Means, K-Medoids, DIANA, silhouette, ACP, graphe k-distance, méthode du coude)
# DBSCAN et AGNES utilisent des fonctions prédéfinies (sklearn et scipy).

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
# K-Means
# ---------------------------------------------------------------------------
def kmeans(X, k, max_iter=100, nb_essais=5, seed=SEED):
    # 1. on choisit k points au hasard comme centres
    # 2. chaque point va dans le cluster du centre le plus proche
    # 3. chaque centre devient la moyenne des points de son cluster
    # 4. on recommence 2 et 3 jusqu'à ce que les centres ne bougent plus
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


# ---------------------------------------------------------------------------
# K-Medoids
# ---------------------------------------------------------------------------
def kmedoids(D, k, max_iter=100, nb_essais=3, seed=SEED):
    # comme K-Means mais le centre (médoïde) est un VRAI point du dataset :
    # celui qui a la plus petite somme des distances aux autres points de son cluster.
    # Plus robuste aux valeurs aberrantes qu'une moyenne.
    np.random.seed(seed)
    n = len(D)
    meilleur = None
    for essai in range(nb_essais):
        medoides = np.random.choice(n, k, replace=False)
        for iteration in range(max_iter):
            labels = np.argmin(D[:, medoides], axis=1)
            nouveaux = medoides.copy()
            for c in range(k):
                indices = np.where(labels == c)[0]
                if len(indices) > 0:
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


# ---------------------------------------------------------------------------
# DIANA (DIvisive ANAlysis) : hiérarchique descendant
# ---------------------------------------------------------------------------
def diana(D, k):
    # On part d'un seul cluster qui contient tout, puis à chaque étape :
    # 1. on choisit le cluster qui a le plus grand diamètre (la plus grande distance entre deux de ses points)
    # 2. le point le plus "isolé" (plus grande distance moyenne aux autres) forme un groupe à part
    # 3. on déplace vers ce groupe les points plus proches de lui (en moyenne) que du reste
    # 4. on recommence jusqu'à avoir k clusters
    n = len(D)
    clusters = [np.arange(n)]
    historique = []

    while len(clusters) < k:
        diametres = [D[np.ix_(c, c)].max() if len(c) > 1 else 0 for c in clusters]
        j = int(np.argmax(diametres))
        if diametres[j] == 0:
            break
        c = clusters.pop(j)
        sous = D[np.ix_(c, c)]
        m = len(c)

        # le point le plus isolé commence le nouveau groupe
        premier = int(np.argmax(sous.sum(axis=1) / (m - 1)))
        dans_groupe = np.zeros(m, dtype=bool)
        dans_groupe[premier] = True
        somme_groupe = sous[:, premier].copy()            # somme des distances vers le nouveau groupe
        somme_reste = sous.sum(axis=1) - somme_groupe      # somme des distances vers le reste

        while (~dans_groupe).sum() > 1:
            nb_groupe = dans_groupe.sum()
            nb_reste = (~dans_groupe).sum()
            # pour un point du reste : distance moyenne au reste (sans lui-même) - distance moyenne au groupe
            difference = somme_reste / (nb_reste - 1) - somme_groupe / nb_groupe
            difference[dans_groupe] = -np.inf
            meilleur = int(np.argmax(difference))
            if difference[meilleur] <= 0:
                break
            dans_groupe[meilleur] = True
            somme_groupe += sous[:, meilleur]
            somme_reste -= sous[:, meilleur]

        clusters.append(c[dans_groupe])
        clusters.append(c[~dans_groupe])
        historique.append({'étape': len(historique) + 1, 'diamètre du cluster divisé': round(float(diametres[j]), 4),
                           'taille avant': m, 'nouveau groupe': int(dans_groupe.sum()),
                           'reste': int((~dans_groupe).sum())})

    labels = np.zeros(n, dtype=int)
    for numero in range(len(clusters)):
        labels[clusters[numero]] = numero
    return {'labels': labels, 'historique': pd.DataFrame(historique)}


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
