# Arbre de décision (C4.5 / CART) - classification
# Principe : l'arbre pose des questions « attribut ≤ seuil ? » et choisit à chaque nœud la division qui sépare
# le mieux les classes (gain ratio pour C4.5, indice de Gini pour CART).

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.mesures import SEED, separer_indices, calculer_mesures

NOM = 'Arbre de décision (C4.5 / CART)'


def parametres(donnees, classes, positive):
    st.markdown("**Principe :** l'arbre pose des questions du type « attribut ≤ seuil ? » et choisit à chaque nœud "
                "la division qui sépare le mieux les classes.")
    critere = st.radio("Algorithme", ['C4.5 (entropie)', 'CART (Gini)'], horizontal=True)
    if critere.startswith('C4.5'):
        st.caption("C4.5 utilise le **gain ratio**. sklearn n'implémente pas exactement le gain ratio : le critère "
                   "`entropy` est le plus proche (comme dans le TP3).")
    else:
        st.caption("CART construit un arbre **binaire** avec l'**indice de Gini** : $Gini = 1 - \\sum p_i^2$. "
                   "`DecisionTreeClassifier` de sklearn est une implémentation de CART.")

    c1, c2 = st.columns(2)
    profondeur = c1.slider("Profondeur maximale (0 = illimitée)", 0, 20, 0)
    elagage = c2.radio("Élagage (ccp_alpha)", ['automatique (validation)', 'aucun'],
                       help="Plus alpha est grand, plus on coupe de branches : l'arbre est plus simple et généralise mieux. "
                            "Automatique : alpha est choisi sur une validation prise dans le train. Aucun : alpha = 0.")
    st.caption("Pas besoin de normalisation : un arbre compare une seule variable à la fois avec un seuil.")
    return {'critere': 'entropy' if critere.startswith('C4.5') else 'gini', 'nom': critere.split(' ')[0],
            'profondeur': None if profondeur == 0 else profondeur, 'elagage': elagage}


def choisir_alpha(X_train, y_train, critere, profondeur, classes, positive):
    # même idée que le TP3, mais on choisit alpha sur une validation (et pas sur le test)
    tr, val = separer_indices(len(y_train), 0.2, SEED, y_train)
    arbre = DecisionTreeClassifier(criterion=critere, max_depth=profondeur, random_state=SEED)
    chemin = arbre.cost_complexity_pruning_path(X_train[tr], y_train[tr])
    alphas = np.unique(chemin.ccp_alphas)
    if len(alphas) > 30:   # trop de valeurs : on en garde 30 réparties
        alphas = alphas[np.linspace(0, len(alphas) - 1, 30).astype(int)]

    lignes = []
    for a in alphas:
        arbre = DecisionTreeClassifier(criterion=critere, max_depth=profondeur, ccp_alpha=a, random_state=SEED)
        arbre.fit(X_train[tr], y_train[tr])
        res = calculer_mesures(y_train[val], arbre.predict(X_train[val]), classes, positive)
        lignes.append({'alpha': a, 'feuilles': arbre.get_n_leaves(), 'F1 validation': res['F1-score'],
                       'accuracy validation': res['Accuracy']})
    courbe = pd.DataFrame(lignes)
    # meilleur F1 ; en cas d'égalité on prend le plus grand alpha (l'arbre le plus simple)
    meilleur_f1 = courbe['F1 validation'].max()
    meilleur_alpha = courbe[courbe['F1 validation'] >= meilleur_f1 - 1e-9]['alpha'].max()
    return meilleur_alpha, courbe


def creer_modele(p, X_train, X_test, y_train, features, classes, positive):
    extras = {}
    alpha = 0.0   # élagage « aucun »
    if p['elagage'] == 'automatique (validation)':
        alpha, courbe = choisir_alpha(X_train, y_train, p['critere'], p['profondeur'], classes, positive)
        extras['courbe_alpha'] = courbe
    modele = DecisionTreeClassifier(criterion=p['critere'], max_depth=p['profondeur'], ccp_alpha=alpha,
                                    random_state=SEED)
    extras['alpha'] = alpha
    description = (f"profondeur max {p['profondeur'] if p['profondeur'] else 'illimitée'}, "
                   f"élagage {p['elagage']} (alpha = {alpha:.4f})")
    return modele, X_train, X_test, p['nom'], description, extras


def afficher(res):
    modele = res['modele']
    extras = res['extras']
    features = res['features']
    st.subheader("L'arbre")
    c1, c2, c3 = st.columns(3)
    c1.metric("Profondeur", modele.get_depth())
    c2.metric("Nombre de feuilles", modele.get_n_leaves())
    c3.metric("ccp_alpha utilisé", f"{extras['alpha']:.4f}")

    if 'courbe_alpha' in extras:
        courbe = extras['courbe_alpha']
        fig, ax1 = plt.subplots(figsize=(8, 3.5))
        ax1.plot(courbe['alpha'], courbe['F1 validation'], marker='o', label='F1 validation')
        ax1.axvline(extras['alpha'], color='red', linestyle='--', label='alpha choisi')
        ax1.set_xlabel('ccp_alpha')
        ax1.set_ylabel('F1 (validation)')
        ax2 = ax1.twinx()
        ax2.plot(courbe['alpha'], courbe['feuilles'], color='gray', alpha=0.5, label='nb feuilles')
        ax2.set_ylabel('nombre de feuilles')
        ax1.legend(loc='lower left')
        ax1.set_title("Élagage : F1 de validation et taille de l'arbre selon alpha")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Alpha choisi = celui qui donne le meilleur F1 sur la validation ; en cas d'égalité, le plus grand "
                   "(arbre le plus simple). Le test n'est jamais utilisé pour ce choix.")

    profondeur_affichee = st.slider("Profondeur affichée dans le dessin", 1, max(1, min(6, modele.get_depth())),
                                    min(3, max(1, modele.get_depth())))
    largeur = min(30, 4 * 2 ** profondeur_affichee)
    fig, ax = plt.subplots(figsize=(largeur, 3 + 2.2 * profondeur_affichee))
    plot_tree(modele, feature_names=features, class_names=[str(c) for c in modele.classes_], filled=True,
              rounded=True, max_depth=profondeur_affichee, fontsize=8, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
