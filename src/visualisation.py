# Page 3 : visualisation des données

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src import nettoyage as nt
from src.mesures import matrice_correlation, correlation, droite_moindres_carres
from src.etat import a_des_donnees

COULEURS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD']


def colonnes_groupes(df, max_categories=10):
    # colonnes qui peuvent servir à colorer par groupe (peu de valeurs différentes)
    return [c for c in df.columns if 1 < df[c].nunique() <= max_categories]


def afficher(fig):
    st.pyplot(fig)
    plt.close(fig)


def histogramme(df):
    numeriques = nt.colonnes_numeriques(df)
    c1, c2, c3 = st.columns(3)
    colonne = c1.selectbox("Colonne", numeriques)
    groupe = c2.selectbox("Colorer par", ['(aucun)'] + colonnes_groupes(df))
    nb_barres = c3.slider("Nombre de barres", 5, 60, 25)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    if groupe == '(aucun)':
        ax.hist(df[colonne].dropna(), bins=nb_barres, color=COULEURS[0], edgecolor='white')
    else:
        valeurs_groupe = sorted(df[groupe].dropna().unique(), key=str)
        for i in range(len(valeurs_groupe)):
            donnees = df[df[groupe] == valeurs_groupe[i]][colonne].dropna()
            ax.hist(donnees, bins=nb_barres, alpha=0.5, color=COULEURS[i % 10], label=str(valeurs_groupe[i]))
        ax.legend(title=groupe)
    ax.set_xlabel(colonne)
    ax.set_ylabel("nombre de lignes")
    ax.set_title(f"Distribution de {colonne}")
    afficher(fig)

    x = df[colonne].dropna()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Moyenne", round(x.mean(), 3))
    c2.metric("Médiane", round(x.median(), 3))
    c3.metric("Écart-type", round(x.std(), 3))
    c4.metric("Asymétrie", round(x.skew(), 3))
    st.caption("Asymétrie > 0 : la distribution est étalée vers les grandes valeurs ; < 0 : vers les petites valeurs.")


def boxplot(df):
    numeriques = nt.colonnes_numeriques(df)
    c1, c2 = st.columns(2)
    colonne = c1.selectbox("Colonne", numeriques)
    groupe = c2.selectbox("Comparer par groupe", ['(aucun)'] + colonnes_groupes(df))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    if groupe == '(aucun)':
        ax.boxplot(df[colonne].dropna())
        ax.set_xticks([1], [colonne])
    else:
        valeurs_groupe = sorted(df[groupe].dropna().unique(), key=str)
        donnees = [df[df[groupe] == v][colonne].dropna() for v in valeurs_groupe]
        ax.boxplot(donnees)
        ax.set_xticks(range(1, len(valeurs_groupe) + 1), [str(v) for v in valeurs_groupe])
        ax.set_xlabel(groupe)
    ax.set_ylabel(colonne)
    ax.set_title(f"Boxplot de {colonne}")
    afficher(fig)


def nuage_points(df):
    numeriques = nt.colonnes_numeriques(df)
    if len(numeriques) < 2:
        st.warning("Il faut au moins deux colonnes numériques.")
        return
    c1, c2, c3 = st.columns(3)
    x_col = c1.selectbox("Axe X", numeriques, index=0)
    y_col = c2.selectbox("Axe Y", numeriques, index=1)
    groupe = c3.selectbox("Colorer par", ['(aucun)'] + colonnes_groupes(df))
    tendance = st.checkbox("Afficher la droite de tendance (moindres carrés)", value=True)

    donnees = df[[x_col, y_col] + ([groupe] if groupe != '(aucun)' else [])].dropna()
    fig, ax = plt.subplots(figsize=(9, 5))
    if groupe == '(aucun)':
        ax.scatter(donnees[x_col], donnees[y_col], s=12, alpha=0.5, color=COULEURS[0])
    else:
        valeurs_groupe = sorted(donnees[groupe].unique(), key=str)
        for i in range(len(valeurs_groupe)):
            d = donnees[donnees[groupe] == valeurs_groupe[i]]
            ax.scatter(d[x_col], d[y_col], s=12, alpha=0.6, color=COULEURS[i % 10], label=str(valeurs_groupe[i]))
        ax.legend(title=groupe)

    r = correlation(donnees[x_col], donnees[y_col])
    if tendance and donnees[x_col].nunique() > 1:
        a, b = droite_moindres_carres(donnees[x_col], donnees[y_col])
        xs = np.linspace(donnees[x_col].min(), donnees[x_col].max(), 100)
        ax.plot(xs, a * xs + b, color='red', linewidth=2, label=f'Y = {a:.3f} X + {b:.3f}')
        ax.legend()
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"{y_col} en fonction de {x_col}  (r = {r:.3f})")
    afficher(fig)

    if abs(r) >= 0.7:
        force = "forte"
    elif abs(r) >= 0.4:
        force = "moyenne"
    elif abs(r) >= 0.2:
        force = "faible"
    else:
        force = "très faible ou inexistante"
    sens = "positive" if r > 0 else "négative"
    st.write(f"Corrélation de Pearson r = **{r:.3f}** : relation linéaire **{force}** ({sens}).")


def carte_correlation(df):
    numeriques = nt.colonnes_numeriques(df)
    if len(numeriques) < 2:
        st.warning("Il faut au moins deux colonnes numériques.")
        return
    colonnes = st.multiselect("Colonnes", numeriques, default=numeriques[:15])
    if len(colonnes) < 2:
        return

    mat = matrice_correlation(df, colonnes)
    n = len(colonnes)
    taille = max(6, n * 0.6)
    fig, ax = plt.subplots(figsize=(taille, taille * 0.8))
    image = ax.imshow(mat.values, cmap='coolwarm', vmin=-1, vmax=1)
    fig.colorbar(image)
    ax.set_xticks(range(n), colonnes, rotation=60, ha='right')
    ax.set_yticks(range(n), colonnes)
    if n <= 15:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{mat.values[i][j]:.2f}", ha='center', va='center', fontsize=7)
    ax.set_title("Matrice de corrélation (Pearson)")
    afficher(fig)

    # paires de variables très corrélées = information redondante
    paires = []
    for i in range(n):
        for j in range(i + 1, n):
            if abs(mat.values[i][j]) >= 0.8:
                paires.append((colonnes[i], colonnes[j], round(mat.values[i][j], 3)))
    if len(paires) > 0:
        st.warning("Variables très corrélées entre elles (|r| ≥ 0.8) : elles donnent presque la même information "
                   "(multicolinéarité, gênant surtout pour la régression linéaire).")
        st.dataframe(pd.DataFrame(paires, columns=['variable 1', 'variable 2', 'r']), hide_index=True)


def barres_categories(df):
    candidates = [c for c in df.columns if 1 < df[c].nunique() <= 30]
    if len(candidates) == 0:
        st.warning("Aucune colonne avec moins de 30 catégories.")
        return
    colonne = st.selectbox("Colonne", candidates)
    compte = df[colonne].value_counts(dropna=False)
    noms = [str(v) for v in compte.index]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(noms, compte.values, color=COULEURS[0])
    ax.set_ylabel("nombre de lignes")
    ax.set_title(f"Catégories de {colonne}")
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    afficher(fig)


def distribution_classes(df):
    candidates = [c for c in df.columns if 1 < df[c].nunique() <= 20]
    if len(candidates) == 0:
        st.warning("Aucune colonne ne ressemble à une variable de classe (2 à 20 valeurs différentes).")
        return
    colonne = st.selectbox("Variable cible (classe)", candidates, index=len(candidates) - 1)
    compte = df[colonne].value_counts()
    pourcentages = compte / compte.sum() * 100

    fig, ax = plt.subplots(figsize=(8, 4))
    barres = ax.bar([str(v) for v in compte.index], compte.values, color=COULEURS[:len(compte)])
    for i in range(len(barres)):
        ax.text(barres[i].get_x() + barres[i].get_width() / 2, barres[i].get_height(),
                f"{pourcentages.values[i]:.1f}%", ha='center', va='bottom')
    ax.set_ylabel("nombre de lignes")
    ax.set_title(f"Distribution des classes de {colonne}")
    afficher(fig)

    rapport = compte.min() / compte.max()
    if rapport < 0.5:
        st.warning(f"Classes déséquilibrées : la plus petite classe est {1 / rapport:.1f} fois plus petite que la plus grande. "
                   "L'accuracy peut être trompeuse, regardez aussi le recall et le F1-score de la petite classe.")
    else:
        st.success("Les classes sont assez équilibrées.")


def render():
    st.header("📊 Visualisation")
    if not a_des_donnees():
        st.info("Chargez d'abord un jeu de données dans la page **Chargement**.")
        return
    df = st.session_state.df

    if len(nt.colonnes_numeriques(df)) == 0:
        st.warning("Aucune colonne numérique : convertissez d'abord les colonnes dans **Prétraitement → Texte & types**.")
        return

    type_graphique = st.radio("Type de graphique", ['Histogramme', 'Boxplot', 'Nuage de points',
                                                    'Matrice de corrélation', 'Catégories', 'Distribution des classes'],
                              horizontal=True)
    st.divider()

    if type_graphique == 'Histogramme':
        histogramme(df)
    elif type_graphique == 'Boxplot':
        boxplot(df)
    elif type_graphique == 'Nuage de points':
        nuage_points(df)
    elif type_graphique == 'Matrice de corrélation':
        carte_correlation(df)
    elif type_graphique == 'Catégories':
        barres_categories(df)
    else:
        distribution_classes(df)
