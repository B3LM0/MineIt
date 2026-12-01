# AGNES (AGglomerative NESting) - clustering hiérarchique ascendant (fonctions de scipy)
# Au départ chaque point est un cluster, puis on fusionne à chaque étape les deux clusters les plus proches,
# jusqu'à n'en avoir plus qu'un. On coupe ensuite le dendrogramme pour obtenir k clusters.

import matplotlib.pyplot as plt
import streamlit as st
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

NOM = 'AGNES'
PRINCIPE = ("Hiérarchique **ascendant** : au départ chaque point est un cluster, puis on fusionne à chaque étape les "
            "deux clusters les plus proches, jusqu'à n'en avoir plus qu'un. On coupe ensuite le **dendrogramme** "
            "pour obtenir k clusters.")
UTILISE_K = True
COLONNE_COUDE = None   # pour AGNES on choisit k avec la silhouette et le dendrogramme


def parametres(Xs, D):
    lien = st.selectbox("Critère de liaison (distance entre deux clusters)", ['ward', 'average', 'complete', 'single'],
                        help="ward : fusion qui augmente le moins l'inertie | average : distance moyenne | "
                             "complete : distance maximale | single : distance minimale")
    return {'lien': lien}


def lancer(p, X, D, idx):
    Z = linkage(X[idx], method=p['lien'])                   # toutes les fusions successives
    labels = fcluster(Z, p['k'], criterion='maxclust') - 1   # on coupe l'arbre pour avoir k clusters
    return labels, idx, {'Z': Z}


def courbe(p, Xs, D, k_max):
    # l'arbre des fusions est calculé une seule fois, puis coupé à chaque k
    Z = linkage(Xs, method=p['lien'])
    return [{'k': k, 'labels': fcluster(Z, k, criterion='maxclust') - 1} for k in range(1, k_max + 1)]


def description(p):
    return f"k = {p['k']}, liaison {p['lien']}"


def afficher(res):
    st.subheader("Dendrogramme")
    Z = res['infos']['Z']
    k = len(set(res['labels']))
    coupe = (Z[-k, 2] + Z[-(k - 1), 2]) / 2 if k >= 2 else Z[-1, 2]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    dendrogram(Z, truncate_mode='lastp', p=30, ax=ax, color_threshold=coupe, leaf_font_size=8)
    ax.axhline(coupe, color='red', linestyle='--', label=f'coupe → {k} clusters')
    ax.set_ylabel('distance de fusion')
    ax.set_title("Dendrogramme AGNES (30 dernières fusions)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Chaque fusion est dessinée à la hauteur de la distance entre les deux clusters fusionnés. "
               "Couper au-dessus d'un grand saut vertical donne des clusters bien séparés.")
