# KNN (k plus proches voisins) - classification
# Principe : pour classer un exemple, on cherche les k exemples du train les plus proches et on prend
# la classe majoritaire parmi eux.

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.neighbors import KNeighborsClassifier

from src.mesures import SEED, separer_indices, normaliser_zscore, calculer_mesures

NOM = 'KNN (k plus proches voisins)'


def chercher_meilleur_k(X_train, y_train, normaliser, distance, classes, positive):
    # on choisit k sur une partie "validation" du train, jamais sur le test (sinon c'est de la triche)
    tr, val = separer_indices(len(y_train), 0.2, SEED, y_train)
    Xa, Xv = X_train[tr], X_train[val]
    if normaliser:
        Xa, Xv = normaliser_zscore(Xa, Xv)

    lignes = []
    for k in range(1, min(31, len(tr)), 2):   # k impair pour éviter les égalités de vote
        modele = KNeighborsClassifier(n_neighbors=k, metric=distance)
        modele.fit(Xa, y_train[tr])
        pred = modele.predict(Xv)
        res = calculer_mesures(y_train[val], pred, classes, positive)
        res['k'] = k
        lignes.append(res)
    courbe = pd.DataFrame(lignes)
    # meilleur k selon le F1-score (et pas la précision comme dans le TP1)
    meilleur_k = int(courbe.loc[courbe['F1-score'].idxmax(), 'k'])
    return courbe, meilleur_k


def parametres(donnees, classes, positive):
    st.markdown("**Principe :** pour classer un exemple, on cherche les **k** exemples du train les plus proches "
                "(distance) et on prend la classe majoritaire parmi eux.")
    if 'knn_k' not in st.session_state:
        st.session_state.knn_k = 5

    c1, c2 = st.columns(2)
    distance = c1.selectbox("Distance", ['euclidean', 'manhattan'],
                            format_func=lambda d: 'euclidienne' if d == 'euclidean' else 'manhattan')
    normaliser = c2.checkbox("Normaliser (Z-score, statistiques du train)", value=True,
                             help="Indispensable pour KNN : sinon les variables avec de grandes valeurs dominent la distance.")

    if st.button("🔍 Chercher le meilleur k (sur une validation prise dans le train)"):
        with st.spinner("Test de k = 1, 3, 5, ... 29"):
            courbe, meilleur = chercher_meilleur_k(donnees['X_train'], donnees['y_train'], normaliser,
                                                   distance, classes, positive)
        st.session_state.courbe_k = courbe
        st.session_state.knn_k = meilleur

    k = st.slider("Nombre de voisins k", 1, 50, key='knn_k')

    if st.session_state.get('courbe_k') is not None:
        courbe = st.session_state.courbe_k
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(courbe['k'], courbe['Precision'], marker='o', label='Précision')
        ax.plot(courbe['k'], courbe['Recall'], marker='s', label='Rappel')
        ax.plot(courbe['k'], courbe['F1-score'], marker='^', label='F-mesure')
        ax.set_xlabel('k')
        ax.set_ylabel('score (validation)')
        ax.set_title('Choix de k sur la validation')
        ax.set_xticks(list(courbe['k']))
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
        plt.close(fig)
        meilleur = int(courbe.loc[courbe['F1-score'].idxmax(), 'k'])
        st.caption(f"Meilleur k selon le F1-score de validation : **{meilleur}** (le curseur a été mis à cette valeur).")

    return {'k': k, 'distance': distance, 'normaliser': normaliser}


def creer_modele(p, X_train, X_test, y_train, features, classes, positive):
    # renvoie le modèle (pas encore entraîné) et les données qu'il doit utiliser
    if p['normaliser']:
        X_train, X_test = normaliser_zscore(X_train, X_test)
    modele = KNeighborsClassifier(n_neighbors=p['k'], metric=p['distance'])
    description = f"k = {p['k']}, distance {p['distance']}, normalisation : {'oui' if p['normaliser'] else 'non'}"
    return modele, X_train, X_test, 'KNN', description, {}


def afficher(res):
    # rien de plus à afficher pour KNN (le modèle ne « résume » pas les données : il garde tout le train)
    pass
