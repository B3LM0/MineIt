# DIANA (DIvisive ANAlysis) - clustering hiérarchique descendant (programmé à la main)
# On part d'un seul cluster qui contient tout, puis à chaque étape :
# 1. on choisit le cluster qui a le plus grand diamètre (la plus grande distance entre deux de ses points)
# 2. le point le plus "isolé" (plus grande distance moyenne aux autres) forme un groupe à part
# 3. on déplace vers ce groupe les points plus proches de lui (en moyenne) que du reste
# 4. on recommence jusqu'à avoir k clusters

import numpy as np
import pandas as pd
import streamlit as st

NOM = 'DIANA'
PRINCIPE = ("Hiérarchique **descendant** : au départ un seul cluster contient tout. À chaque étape on divise le "
            "cluster de plus grand **diamètre** : son point le plus isolé forme un nouveau groupe et on y déplace les "
            "points plus proches de ce groupe que du reste.")
UTILISE_K = True
COLONNE_COUDE = None   # pour DIANA on choisit k avec la silhouette


def diana(D, k):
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


def parametres(Xs, D):
    return {}   # seulement k, choisi dans la page


def lancer(p, X, D, idx):
    res = diana(D, p['k'])
    return res['labels'], idx, {'historique': res['historique']}


def courbe(p, Xs, D, k_max):
    return [{'k': k, 'labels': diana(D, k)['labels']} for k in range(1, k_max + 1)]


def description(p):
    return f"k = {p['k']}"


def afficher(res):
    st.subheader("Divisions successives")
    st.dataframe(res['infos']['historique'], hide_index=True)
