# DBSCAN - clustering par densité (fonction de sklearn)
# Un point est « central » s'il a au moins min_points voisins à une distance ≤ eps.
# Les zones denses forment les clusters, les points isolés sont du bruit (label -1).
# Pas besoin de donner k. Le graphe k-distance (clustering_calculs.py) aide à choisir eps.

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.cluster import DBSCAN

from src.clustering_calculs import k_distances, point_du_coude

NOM = 'DBSCAN'
PRINCIPE = ("Clustering par **densité** : un point est « central » s'il a au moins **min_points** voisins à une distance "
            "≤ **eps**. Les zones denses forment les clusters, les points isolés sont du **bruit**. "
            "Pas besoin de donner k, et les clusters peuvent avoir n'importe quelle forme.")
UTILISE_K = False
COLONNE_COUDE = None


def parametres(Xs, D):
    p = {}
    if 'clu_eps' not in st.session_state:
        st.session_state.clu_eps = 0.5
    c1, c2 = st.columns(2)
    p['min_points'] = c1.slider("min_points (voisins minimum pour être un point central)", 2, 50,
                                min(50, max(4, 2 * Xs.shape[1])),
                                help="Règle souvent utilisée : 2 × nombre de variables.")
    if c2.button("📈 Graphe k-distance (pour choisir eps)"):
        kd = k_distances(D, p['min_points'])
        position = point_du_coude(np.arange(len(kd)), kd)
        st.session_state.kdist = {'kd': kd, 'eps': float(kd[position]), 'min_points': p['min_points']}
        st.session_state.clu_eps = round(float(kd[position]), 3)
    p['eps'] = st.number_input("eps (rayon du voisinage)", min_value=0.001, step=0.05, format="%.3f", key='clu_eps')

    info = st.session_state.get('kdist')
    if info is not None:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(info['kd'])
        ax.axhline(info['eps'], color='red', linestyle='--', label=f"eps suggéré = {info['eps']:.3f}")
        ax.set_xlabel('points triés')
        ax.set_ylabel(f"distance au {info['min_points'] - 1}e voisin")
        ax.set_title("Graphe k-distance : le coude donne eps")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Avant le coude : points dans des zones denses. Après : points isolés (bruit). "
                   "eps = distance au niveau du coude.")
    return p


def lancer(p, X, D, idx):
    labels = DBSCAN(eps=p['eps'], min_samples=p['min_points']).fit(X[idx]).labels_
    return labels, idx, {}


def description(p):
    return f"eps = {p['eps']}, min_points = {p['min_points']}"


def afficher(res):
    clusters = [c for c in np.unique(res['labels']) if c != -1]
    if len(clusters) <= 1:
        st.warning("DBSCAN n'a trouvé qu'un seul cluster (ou aucun) : eps est trop grand ou trop petit. "
                   "Utilisez le graphe k-distance pour choisir eps.")
