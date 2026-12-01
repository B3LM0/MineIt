# Régression linéaire multiple - régression
# Principe : Y = b0 + b1 X1 + b2 X2 + ... + bn Xn. Chaque coefficient bi indique de combien Y change quand Xi
# augmente de 1 et que les autres variables ne changent pas. Les coefficients sont trouvés par les moindres carrés.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression

from src.mesures import normaliser_zscore, correlation

NOM = 'Régression linéaire multiple'


def paires_correlees(X_train, features, seuil=0.8):
    # paires de variables très corrélées entre elles (multicolinéarité)
    paires = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            r = correlation(X_train[:, i], X_train[:, j])
            if abs(r) >= seuil:
                paires.append((features[i], features[j], round(r, 3)))
    return paires


def parametres(donnees, features):
    st.markdown("**Principe :** $Y = b_0 + b_1 X_1 + b_2 X_2 + \\dots + b_n X_n$. Chaque coefficient $b_i$ indique de "
                "combien Y change quand $X_i$ augmente de 1 **et que les autres variables ne changent pas**. "
                "Les coefficients sont toujours trouvés par les moindres carrés.")
    st.caption("Pas besoin de normaliser pour prédire. Par contre, pour **comparer l'influence** des variables, "
               "le modèle est aussi entraîné sur des données normalisées (comme dans le TP4).")
    return {}


def entrainer(p, donnees, features):
    X_train, X_test, y_train = donnees['X_train'], donnees['X_test'], donnees['y_train']
    modele = LinearRegression()
    modele.fit(X_train, y_train)
    y_pred = modele.predict(X_test)
    y_pred_train = modele.predict(X_train)
    # même modèle sur données normalisées pour comparer l'influence des variables
    X_train_n, X_test_n = normaliser_zscore(X_train, X_test)
    modele_norm = LinearRegression()
    modele_norm.fit(X_train_n, y_train)
    extras = {'coef_norm': modele_norm.coef_,
              'rang': np.linalg.matrix_rank(np.column_stack([np.ones(len(X_train)), X_train])),
              'paires': paires_correlees(X_train, features)}
    return {'modele': modele, 'y_pred': y_pred, 'y_pred_train': y_pred_train, 'extras': extras,
            'nom_court': 'Régression linéaire multiple', 'description': f"{len(features)} variables",
            'utilisees': features}


def ecrire_equation(b0, coefs, noms, max_termes=12):
    equation = f"Y = {b0:.4f}"
    for i in range(min(len(noms), max_termes)):
        signe = '+' if coefs[i] >= 0 else '−'
        equation += f" {signe} {abs(coefs[i]):.4f}·{noms[i]}"
    if len(noms) > max_termes:
        equation += f" + ... ({len(noms) - max_termes} autres termes)"
    return equation


def afficher(res, cible, features):
    e = res['extras']
    modele = res['modele']
    st.subheader("Équation")
    st.code(ecrire_equation(modele.intercept_, modele.coef_, features), language=None)
    st.markdown(f"- **b₀** = {modele.intercept_:.4f} (constante)  \n- **b₁ ... bₙ** : un coefficient par variable (tableau)")

    if e['rang'] < len(features) + 1:
        st.warning("⚠️ Certaines colonnes sont **redondantes** (une colonne est une combinaison exacte des autres, "
                   "par exemple un one-hot avec toutes les catégories). Les coefficients ne sont alors **pas uniques** et "
                   "ne peuvent pas être interprétés. Solution : encoder en one-hot en cochant « supprimer la première catégorie ».")
    if len(e['paires']) > 0:
        st.warning("⚠️ **Multicolinéarité** : ces variables sont très corrélées entre elles (|r| ≥ 0.8). Leurs coefficients "
                   "peuvent avoir des signes ou des tailles surprenants car elles se « partagent » le même effet.")
        st.dataframe(pd.DataFrame(e['paires'], columns=['variable 1', 'variable 2', 'r']), hide_index=True)

    st.subheader("Coefficients et influence des variables")
    tableau = pd.DataFrame({
        'coefficient (données brutes)': modele.coef_,
        'coefficient (données normalisées)': e['coef_norm'],
    }, index=features)
    tableau['influence (valeur absolue)'] = tableau['coefficient (données normalisées)'].abs()
    tableau = tableau.sort_values('influence (valeur absolue)', ascending=False)
    st.dataframe(tableau.round(4))
    st.caption("Les coefficients bruts dépendent de l'unité de chaque variable : on ne peut pas les comparer entre eux. "
               "Sur données normalisées, chaque coefficient = variation de Y quand la variable augmente d'un écart-type : "
               "on peut alors comparer leur influence.")

    a_afficher = tableau.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.4 * len(a_afficher))))
    couleurs = ['#55A868' if c > 0 else '#C44E52' for c in a_afficher['coefficient (données normalisées)']]
    ax.barh(a_afficher.index, a_afficher['coefficient (données normalisées)'], color=couleurs)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('coefficient (données normalisées)')
    ax.set_title("Influence des variables (vert : augmente Y, rouge : diminue Y)")
    st.pyplot(fig)
    plt.close(fig)
