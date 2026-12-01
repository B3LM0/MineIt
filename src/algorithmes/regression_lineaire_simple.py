# Régression linéaire simple - régression
# Principe : on cherche la droite Y = aX + b qui passe le plus près possible des points
# (méthode des moindres carrés). a et b sont calculés à la main (mesures.py, TP4) puis vérifiés avec sklearn.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression

from src.mesures import correlation, droite_moindres_carres

NOM = 'Régression linéaire simple'


def correlations_avec_cible(donnees, features):
    # corrélation de chaque variable avec la cible, calculée sur le train seulement
    valeurs = {}
    for i in range(len(features)):
        valeurs[features[i]] = correlation(donnees['X_train'][:, i], donnees['y_train'])
    return pd.Series(valeurs).sort_values(key=lambda s: -s.abs())


def parametres(donnees, features):
    st.markdown("**Principe :** on cherche la **droite** $Y = aX + b$ qui passe le plus près possible des points "
                "(méthode des **moindres carrés** : on minimise $\\sum (y_i - (a x_i + b))^2$).")
    corr = correlations_avec_cible(donnees, features)
    st.write("Corrélation de chaque variable avec la cible (sur le train) :")
    st.dataframe(pd.DataFrame({'variable': corr.index, 'r': corr.values.round(3),
                               'r²': (corr.values ** 2).round(3)}).head(10), hide_index=True)
    x_col = st.selectbox("Variable explicative X", list(corr.index), index=0,
                         help="Par défaut : la variable la plus corrélée avec la cible (en valeur absolue).")
    return {'x': x_col}


def entrainer(p, donnees, features):
    i = features.index(p['x'])
    x_train = donnees['X_train'][:, i]
    x_test = donnees['X_test'][:, i]
    y_train = donnees['y_train']
    # coefficients calculés à la main (TP4) puis vérifiés avec sklearn
    a, b = droite_moindres_carres(x_train, y_train)
    modele = LinearRegression()
    modele.fit(x_train.reshape(-1, 1), y_train)
    y_pred = modele.predict(x_test.reshape(-1, 1))
    y_pred_train = modele.predict(x_train.reshape(-1, 1))
    r = correlation(x_train, y_train)
    extras = {'a': a, 'b': b, 'a_sklearn': modele.coef_[0], 'b_sklearn': modele.intercept_, 'r': r,
              'x_train': x_train, 'x_test': x_test, 'x': p['x']}
    return {'modele': modele, 'y_pred': y_pred, 'y_pred_train': y_pred_train, 'extras': extras,
            'nom_court': 'Régression linéaire simple', 'description': f"X = {p['x']}", 'utilisees': [p['x']]}


def afficher(res, cible, features):
    e = res['extras']
    st.subheader("Équation de la droite")
    st.markdown(f"### Y = {e['a']:.4f} × {e['x']} + ({e['b']:.4f})")
    st.markdown(f"- **Y** : {cible} (variable cible)  \n- **X** : {e['x']} (variable explicative)  \n"
                f"- **a** = {e['a']:.4f} (coefficient directeur / slope)  \n- **b** = {e['b']:.4f} (constante / intercept)")
    identique = np.isclose(e['a'], e['a_sklearn']) and np.isclose(e['b'], e['b_sklearn'])
    st.caption(f"Calcul à la main : a = {e['a']:.6f}, b = {e['b']:.6f} | sklearn : a = {e['a_sklearn']:.6f}, "
               f"b = {e['b_sklearn']:.6f} → {'identiques ✅' if identique else 'différents ❌'}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(e['x_train'], res['y_train'], s=10, alpha=0.4, label='apprentissage')
    ax.scatter(e['x_test'], res['y_test'], s=12, alpha=0.7, color='orange', label='test')
    xs = np.linspace(min(e['x_train'].min(), e['x_test'].min()), max(e['x_train'].max(), e['x_test'].max()), 100)
    ax.plot(xs, e['a'] * xs + e['b'], color='red', linewidth=2, label=f"Y = {e['a']:.3f} X + ({e['b']:.3f})")
    ax.set_xlabel(e['x'])
    ax.set_ylabel(cible)
    ax.set_title(f"Régression linéaire simple : {cible} en fonction de {e['x']}")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)

    sens = "augmente" if e['a'] > 0 else "diminue"
    st.markdown(f"**Analyse :** quand **{e['x']}** augmente de 1, **{cible}** {sens} en moyenne de **{abs(e['a']):.4f}**. "
                f"La corrélation sur le train est r = {e['r']:.3f}, donc r² = {e['r'] ** 2:.3f} : {e['x']} seule "
                f"explique environ **{e['r'] ** 2 * 100:.1f} %** de la variance de {cible} sur le train.")
