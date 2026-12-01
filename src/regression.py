# Page 5 : régression (linéaire simple, linéaire multiple, réseau de neurones MLP)
# On utilise sklearn seulement pour les modèles. La séparation, les coefficients de la droite,
# les corrélations et les mesures (MSE, RMSE, MAE, R²) sont programmés à la main (repris du TP4).

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

from src import nettoyage as nt
from src.mesures import (SEED, separer_indices, normaliser_zscore, mesures_regression, correlation,
                         droite_moindres_carres, calculer_mesures)
from src.etat import a_des_donnees

MODELES = ['Régression linéaire simple', 'Régression linéaire multiple', 'Réseau de neurones (MLP)']


# ---------------------------------------------------------------------------
# Préparation des données
# ---------------------------------------------------------------------------
def cibles_possibles(df):
    # une cible de régression est une valeur numérique continue (beaucoup de valeurs différentes)
    return [c for c in nt.colonnes_numeriques(df) if df[c].nunique() > 10]


def preparer_donnees(df, cible, features):
    nb_sans_cible = int(df[cible].isnull().sum())
    df = df[df[cible].notnull()].reset_index(drop=True)
    y = df[cible].values.astype(float)
    X = df[features].values.astype(float)

    if nt.est_separe(df):
        est_train = (df[nt.COL_ENSEMBLE] == 'train').values
        train_idx = np.where(est_train)[0]
        test_idx = np.where(~est_train)[0]
        source = "séparation faite dans le Prétraitement"
    else:
        # cible continue : on ne peut pas garder des proportions de classes, on mélange simplement (TP4)
        train_idx, test_idx = separer_indices(len(df), 0.2, SEED)
        source = f"séparation automatique : 20 % de test, seed = {SEED}"

    return {
        'X_train': X[train_idx], 'X_test': X[test_idx],
        'y_train': y[train_idx], 'y_test': y[test_idx],
        'df_test': df.iloc[test_idx], 'source': source, 'nb_sans_cible': nb_sans_cible,
    }


def correlations_avec_cible(donnees, features):
    # corrélation de chaque variable avec la cible, calculée sur le train seulement
    valeurs = {}
    for i in range(len(features)):
        valeurs[features[i]] = correlation(donnees['X_train'][:, i], donnees['y_train'])
    return pd.Series(valeurs).sort_values(key=lambda s: -s.abs())


def paires_correlees(X_train, features, seuil=0.8):
    paires = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            r = correlation(X_train[:, i], X_train[:, j])
            if abs(r) >= seuil:
                paires.append((features[i], features[j], round(r, 3)))
    return paires


# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
def parametres_simple(donnees, features):
    st.markdown("**Principe :** on cherche la **droite** $Y = aX + b$ qui passe le plus près possible des points "
                "(méthode des **moindres carrés** : on minimise $\\sum (y_i - (a x_i + b))^2$).")
    corr = correlations_avec_cible(donnees, features)
    st.write("Corrélation de chaque variable avec la cible (sur le train) :")
    st.dataframe(pd.DataFrame({'variable': corr.index, 'r': corr.values.round(3),
                               'r²': (corr.values ** 2).round(3)}).head(10), hide_index=True)
    x_col = st.selectbox("Variable explicative X", list(corr.index), index=0,
                         help="Par défaut : la variable la plus corrélée avec la cible (en valeur absolue).")
    return {'x': x_col}


def parametres_multiple():
    st.markdown("**Principe :** $Y = b_0 + b_1 X_1 + b_2 X_2 + \\dots + b_n X_n$. Chaque coefficient $b_i$ indique de "
                "combien Y change quand $X_i$ augmente de 1 **et que les autres variables ne changent pas**. "
                "Les coefficients sont toujours trouvés par les moindres carrés.")
    st.caption("Pas besoin de normaliser pour prédire. Par contre, pour **comparer l'influence** des variables, "
               "le modèle est aussi entraîné sur des données normalisées (comme dans le TP4).")
    return {}


def parametres_mlp():
    st.markdown("**Principe :** un réseau de neurones peut apprendre des relations **non linéaires** "
                "(par exemple un produit : prix × quantité), ce que la régression linéaire ne peut pas faire.")
    c1, c2 = st.columns(2)
    texte_couches = c1.text_input("Couches cachées (neurones par couche)", value="32, 16")
    activation = c2.selectbox("Fonction d'activation", ['relu', 'tanh', 'logistic', 'identity'])
    c1, c2 = st.columns(2)
    lr = c1.selectbox("Taux d'apprentissage", [0.0001, 0.001, 0.01, 0.1], index=1)
    max_iter = c2.number_input("Itérations maximum", 50, 3000, 500, step=50)
    try:
        couches = tuple(int(n) for n in texte_couches.replace(' ', '').split(',') if n != '')
    except ValueError:
        st.error("Écrivez les couches sous la forme : 32, 16")
        couches = (32, 16)
    st.caption("Les variables X **et la cible Y** sont normalisées (Z-score, statistiques du train) avant "
               "l'apprentissage : avec une cible de l'ordre de 10 000, le réseau aurait beaucoup de mal à converger. "
               "Les prédictions sont ensuite remises dans l'unité d'origine.")
    return {'couches': couches, 'activation': activation, 'lr': lr, 'max_iter': int(max_iter)}


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
def entrainer(nom_modele, p, donnees, features):
    X_train, X_test = donnees['X_train'], donnees['X_test']
    y_train, y_test = donnees['y_train'], donnees['y_test']
    extras = {}

    if nom_modele == 'Régression linéaire simple':
        i = features.index(p['x'])
        x_train = X_train[:, i]
        x_test = X_test[:, i]
        # coefficients calculés à la main (TP4) puis vérifiés avec sklearn
        a, b = droite_moindres_carres(x_train, y_train)
        modele = LinearRegression()
        modele.fit(x_train.reshape(-1, 1), y_train)
        y_pred = modele.predict(x_test.reshape(-1, 1))
        y_pred_train = modele.predict(x_train.reshape(-1, 1))
        r = correlation(x_train, y_train)
        extras = {'a': a, 'b': b, 'a_sklearn': modele.coef_[0], 'b_sklearn': modele.intercept_, 'r': r,
                  'x_train': x_train, 'x_test': x_test, 'x': p['x']}
        nom_court = 'Régression linéaire simple'
        description = f"X = {p['x']}"
        utilisees = [p['x']]

    elif nom_modele == 'Régression linéaire multiple':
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
        nom_court = 'Régression linéaire multiple'
        description = f"{len(features)} variables"
        utilisees = features

    else:
        X_train_n, X_test_n = normaliser_zscore(X_train, X_test)
        moy_y = y_train.mean()
        ecart_y = y_train.std() if y_train.std() > 0 else 1
        modele = MLPRegressor(hidden_layer_sizes=p['couches'], activation=p['activation'],
                              learning_rate_init=p['lr'], max_iter=p['max_iter'], random_state=SEED)
        with warnings.catch_warnings(record=True) as avertissements:
            warnings.simplefilter('always', ConvergenceWarning)
            modele.fit(X_train_n, (y_train - moy_y) / ecart_y)
        y_pred = modele.predict(X_test_n) * ecart_y + moy_y
        y_pred_train = modele.predict(X_train_n) * ecart_y + moy_y
        extras = {'converge': not any(issubclass(a.category, ConvergenceWarning) for a in avertissements),
                  'loss': modele.loss_curve_, 'n_iter': modele.n_iter_}
        nom_court = 'MLP (régression)'
        description = f"couches {p['couches']}, {p['activation']}, lr = {p['lr']}, max_iter = {p['max_iter']}"
        utilisees = features

    return {
        'nom_court': nom_court, 'description': description, 'modele': modele, 'extras': extras,
        'y_test': y_test, 'y_pred': y_pred, 'y_train': y_train, 'y_pred_train': y_pred_train,
        'mesures_test': mesures_regression(y_test, y_pred),
        'mesures_train': mesures_regression(y_train, y_pred_train),
        'features': utilisees, 'df_test': donnees['df_test'], 'source': donnees['source'],
    }


def enregistrer_resultat(res, cible):
    ligne = {'Tâche': 'Régression', 'Modèle': res['nom_court'], 'Paramètres': res['description'], 'Cible': cible}
    for m in res['mesures_test']:
        ligne[m] = res['mesures_test'][m]
    ligne['R² train'] = res['mesures_train']['R²']
    ligne['Lignes de test'] = len(res['y_test'])
    ligne['Séparation'] = res['source']
    st.session_state.resultats = [r for r in st.session_state.resultats
                                  if not (r['Modèle'] == ligne['Modèle'] and r['Paramètres'] == ligne['Paramètres']
                                          and r['Cible'] == cible)]
    st.session_state.resultats.append(ligne)


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
def ecrire_equation(b0, coefs, noms, max_termes=12):
    equation = f"Y = {b0:.4f}"
    for i in range(min(len(noms), max_termes)):
        signe = '+' if coefs[i] >= 0 else '−'
        equation += f" {signe} {abs(coefs[i]):.4f}·{noms[i]}"
    if len(noms) > max_termes:
        equation += f" + ... ({len(noms) - max_termes} autres termes)"
    return equation


def afficher_simple(res, cible):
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


def afficher_multiple(res, cible, features):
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


def afficher_mlp(res):
    e = res['extras']
    st.subheader("Apprentissage du réseau")
    c1, c2 = st.columns(2)
    c1.metric("Itérations effectuées", e['n_iter'])
    c2.metric("Loss finale (cible normalisée)", f"{e['loss'][-1]:.4f}")
    if e['converge']:
        st.success("Le réseau a convergé avant d'atteindre le nombre maximum d'itérations.")
    else:
        st.warning("⚠️ Le réseau **n'a pas convergé** : augmentez les itérations ou le taux d'apprentissage.")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(e['loss'])
    ax.set_xlabel('itération')
    ax.set_ylabel('loss')
    ax.set_title("Courbe d'apprentissage")
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)


def afficher_graphiques_erreurs(res, cible):
    st.subheader("Valeurs prédites et erreurs (test)")
    y, p = res['y_test'], res['y_pred']
    residus = y - p
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].scatter(y, p, s=10, alpha=0.5)
    mini, maxi = min(y.min(), p.min()), max(y.max(), p.max())
    axes[0].plot([mini, maxi], [mini, maxi], color='red', label='prédiction parfaite')
    axes[0].set_xlabel('valeur réelle')
    axes[0].set_ylabel('valeur prédite')
    axes[0].set_title('Prédit en fonction du réel')
    axes[0].legend()
    axes[1].scatter(p, residus, s=10, alpha=0.5)
    axes[1].axhline(0, color='red')
    axes[1].set_xlabel('valeur prédite')
    axes[1].set_ylabel('résidu (réel − prédit)')
    axes[1].set_title('Résidus')
    axes[2].hist(residus, bins=30, color='#4C72B0', edgecolor='white')
    axes[2].set_xlabel('résidu')
    axes[2].set_title('Distribution des résidus')
    for ax in axes:
        ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Plus les points sont proches de la diagonale rouge, meilleur est le modèle. Les résidus doivent être "
               "répartis au hasard autour de 0 : une forme (courbe, entonnoir) montre une relation que le modèle n'a pas captée.")


def afficher_seuil(res, cible):
    with st.expander("Accuracy, Precision, Recall, F1 avec un seuil (comme dans le TP4)"):
        st.write("Ces mesures sont faites pour la classification. Pour les calculer, on transforme la cible en 2 classes : "
                 "**élevé** (> seuil) et **faible** (≤ seuil), pour les valeurs réelles et pour les prédictions.")
        seuil = st.number_input("Seuil (par défaut : médiane de la cible sur le train)",
                                value=float(np.median(res['y_train'])))
        vrai = np.where(res['y_test'] > seuil, 'élevé', 'faible')
        pred = np.where(res['y_pred'] > seuil, 'élevé', 'faible')
        m = calculer_mesures(vrai, pred, ['faible', 'élevé'], 'élevé')
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m['Accuracy']:.4f}")
        c2.metric("Precision", f"{m['Precision']:.4f}")
        c3.metric("Recall", f"{m['Recall']:.4f}")
        c4.metric("F1-score", f"{m['F1-score']:.4f}")
        st.caption("Ces mesures dépendent beaucoup du seuil : pour une régression, MSE, RMSE, MAE et R² restent les mesures adaptées.")


def afficher_resultats(res, cible, features):
    st.header(f"Résultats : {res['nom_court']}")
    st.caption(f"{res['description']} | {res['source']} | {len(res['y_test'])} lignes de test")

    m = res['mesures_test']
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²", f"{m['R²']:.4f}")
    c2.metric("RMSE", f"{m['RMSE']:.4f}")
    c3.metric("MAE", f"{m['MAE']:.4f}")
    c4.metric("MSE", f"{m['MSE']:.4f}")
    st.caption("R² : part de la variance de la cible expliquée par le modèle (1 = parfait, 0 = pas mieux que prédire la "
               "moyenne, négatif = pire). RMSE et MAE : erreur moyenne, dans l'unité de la cible.")

    r2_train = res['mesures_train']['R²']
    st.write(f"R² sur le **train** : {r2_train:.4f} | sur le **test** : {m['R²']:.4f}")
    if r2_train - m['R²'] > 0.15:
        st.warning(f"⚠️ Le modèle est bien meilleur sur le train que sur le test : signe de **surapprentissage**.")
    if m['R²'] < 0.05:
        st.warning("⚠️ R² proche de 0 (ou négatif) : le modèle ne fait pas mieux que prédire la moyenne. "
                   "Les variables choisies n'expliquent pas la cible.")

    if res['nom_court'] == 'Régression linéaire simple':
        afficher_simple(res, cible)
    elif res['nom_court'] == 'Régression linéaire multiple':
        afficher_multiple(res, cible, features)
    else:
        afficher_mlp(res)

    afficher_graphiques_erreurs(res, cible)
    afficher_seuil(res, cible)

    st.subheader("Prédictions sur le test")
    tableau = res['df_test'][res['features']].copy().reset_index(drop=True)
    tableau['valeur réelle'] = res['y_test']
    tableau['valeur prédite'] = np.round(res['y_pred'], 4)
    tableau['erreur'] = np.round(res['y_test'] - res['y_pred'], 4)
    st.dataframe(tableau.head(300))


# ---------------------------------------------------------------------------
def render():
    st.header("📈 Régression")
    if not a_des_donnees():
        st.info("Chargez d'abord un jeu de données dans la page **Chargement**.")
        return
    df = st.session_state.df

    # --- 1. données
    st.subheader("1. Données")
    cibles = cibles_possibles(df)
    if len(cibles) == 0:
        st.warning("Aucune colonne numérique continue ne peut servir de cible (il faut plus de 10 valeurs différentes).")
        return
    cible = st.selectbox("Variable cible (valeur numérique à prédire)", cibles, index=len(cibles) - 1)

    x = df[cible].dropna()
    if abs(x.mean()) < 1e-6 and abs(x.std() - 1) < 0.01:
        st.warning("⚠️ La cible semble **normalisée** (moyenne 0, écart-type 1) : RMSE et MAE ne seront pas dans "
                   "l'unité d'origine. Il vaut mieux ne pas normaliser la cible dans le Prétraitement.")

    numeriques = [c for c in nt.colonnes_numeriques(df) if c != cible]
    texte = nt.colonnes_texte(df)
    if len(texte) > 0:
        st.warning(f"Colonnes texte non utilisables (à encoder dans le Prétraitement) : {', '.join(texte)}")
    if len(numeriques) == 0:
        st.error("Aucune variable explicative numérique.")
        return
    features = st.multiselect("Variables explicatives", numeriques, default=numeriques)
    if len(features) == 0:
        st.info("Choisissez au moins une variable.")
        return

    manquantes = [c for c in features if df[c].isnull().any()]
    if len(manquantes) > 0:
        st.error(f"Ces variables ont encore des valeurs manquantes : {', '.join(manquantes)}. "
                 "Traitez-les dans **Prétraitement → Valeurs manquantes**.")
        return

    donnees = preparer_donnees(df, cible, features)
    if nt.est_separe(df):
        st.success(f"✂️ {donnees['source']} : {len(donnees['y_train'])} train / {len(donnees['y_test'])} test.")
    else:
        st.info(f"ℹ️ {donnees['source']} : {len(donnees['y_train'])} train / {len(donnees['y_test'])} test.")
    if donnees['nb_sans_cible'] > 0:
        st.caption(f"{donnees['nb_sans_cible']} lignes sans valeur de cible ont été ignorées.")

    # --- 2. modèle
    st.subheader("2. Modèle")
    nom_modele = st.radio("Algorithme", MODELES, horizontal=True)
    if nom_modele == 'Régression linéaire simple':
        p = parametres_simple(donnees, features)
    elif nom_modele == 'Régression linéaire multiple':
        p = parametres_multiple()
    else:
        p = parametres_mlp()

    if st.button("🚀 Entraîner et évaluer", type='primary'):
        with st.spinner("Entraînement en cours..."):
            res = entrainer(nom_modele, p, donnees, features)
        enregistrer_resultat(res, cible)
        res['signature'] = (st.session_state.nom_donnees, len(st.session_state.etapes), cible, tuple(features))
        st.session_state.res_regression = res

    res = st.session_state.get('res_regression')
    signature = (st.session_state.nom_donnees, len(st.session_state.etapes), cible, tuple(features))
    if res is not None and res.get('signature') == signature:
        st.divider()
        afficher_resultats(res, cible, features)
        st.caption("✅ Résultat enregistré pour la page **Comparaison**.")
