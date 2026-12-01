# Page 2 : prétraitement (analyse, nettoyage et transformation des données)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src import nettoyage as nt
from src.mesures import separer_indices, SEED
from src.etat import (a_des_donnees, appliquer_etape, annuler_derniere_etape,
                      reinitialiser, afficher_message_succes)


# ordre conseillé : d'abord les étapes sans statistiques, puis la séparation train/test,
# puis les étapes qui calculent des statistiques (calculées sur le train seulement)
ONGLETS = ["Aperçu", "Texte & types", "Colonnes", "Doublons", "Valeurs invalides", "✂️ Séparation train/test",
           "Valeurs manquantes", "Valeurs aberrantes", "Encodage", "Normalisation", "Historique & export"]

# mots qu'on cherche dans l'historique pour savoir si une étape "avec statistiques" a été faite avant la séparation
ETAPES_AVEC_STATS = ['Valeurs manquantes', 'Valeurs aberrantes', 'Normalisation']


def appliquer(nouveau_df, message):
    appliquer_etape(nouveau_df, message)
    st.rerun()


def colonnes_non_binaires(df):
    # les colonnes 0/1 (one-hot, classes) ne doivent pas être traitées comme des valeurs continues
    return [c for c in nt.colonnes_numeriques(df) if df[c].nunique() > 2]


# ---------------------------------------------------------------------------
# 1. Aperçu
# ---------------------------------------------------------------------------
def onglet_apercu(df):
    st.subheader("Diagnostic automatique")
    problemes = nt.diagnostic(df)
    if len(problemes) == 0:
        st.success("Aucun problème détecté, les données semblent propres 👌")
    else:
        st.write(f"**{len(problemes)} point(s) à vérifier**, dans l'ordre conseillé du nettoyage :")
        for message, onglet in problemes:
            st.markdown(f"- {message} → onglet **{onglet}**")

    st.subheader("Qualité de chaque colonne")
    st.dataframe(nt.rapport_qualite(df), hide_index=True)

    numeriques = nt.colonnes_numeriques(df)
    if len(numeriques) > 0:
        st.subheader("Statistiques des colonnes numériques")
        stats = pd.DataFrame({
            'moyenne': df[numeriques].mean(),
            'médiane': df[numeriques].median(),
            'écart-type': df[numeriques].std(),
            'minimum': df[numeriques].min(),
            'maximum': df[numeriques].max(),
        })
        st.dataframe(stats.round(3))

    texte = nt.colonnes_texte(df)
    if len(texte) > 0:
        st.subheader("Statistiques des colonnes texte")
        lignes = []
        for c in texte:
            mode = df[c].mode()
            lignes.append({'colonne': c, 'valeurs uniques': df[c].nunique(),
                           'plus fréquente': mode[0] if len(mode) > 0 else None,
                           'fréquence': int((df[c] == mode[0]).sum()) if len(mode) > 0 else 0})
        st.dataframe(pd.DataFrame(lignes), hide_index=True)

    st.subheader("Premières lignes")
    st.dataframe(df.head(20))


# ---------------------------------------------------------------------------
# 2. Texte & types
# ---------------------------------------------------------------------------
def onglet_texte(df):
    # --- marqueurs de valeurs manquantes
    st.subheader("1. Valeurs manquantes déguisées")
    st.caption("Certaines valeurs comme 'NULL', 'unknown', 'N/A' ou une case avec seulement des espaces "
               "veulent dire « pas de valeur », mais pandas les lit comme du texte normal.")
    marqueurs = nt.trouver_marqueurs(df)
    if len(marqueurs) == 0:
        st.success("Aucun marqueur trouvé.")
    else:
        st.dataframe(pd.DataFrame({'marqueur': list(marqueurs.keys()), 'nombre': list(marqueurs.values())}),
                     hide_index=True)
        choisis = st.multiselect("Marqueurs à remplacer par une vraie valeur manquante",
                                 list(marqueurs.keys()), default=list(marqueurs.keys()))
        if st.button("Remplacer par des valeurs manquantes", key='btn_marqueurs'):
            total = sum(marqueurs[m] for m in choisis)
            appliquer(nt.remplacer_marqueurs(df, choisis), f"{total} marqueurs ({', '.join(choisis)}) remplacés par des valeurs manquantes")

    st.divider()

    # --- uniformiser le texte
    st.subheader("2. Uniformiser l'écriture des catégories")
    st.caption("Exemple : ' Cash', 'CASH' et 'cash' doivent être la même catégorie.")
    texte = nt.colonnes_texte(df)
    variantes = nt.variantes_texte(df)
    if len(variantes) > 0:
        for c in variantes:
            st.markdown(f"- **{c}** : {variantes[c][0]} écritures → {variantes[c][1]} catégories")
    else:
        st.success("Pas d'écritures différentes détectées.")

    if len(texte) > 0:
        colonnes = st.multiselect("Colonnes à uniformiser", texte, default=list(variantes.keys()), key='unif_cols')
        c1, c2 = st.columns(2)
        casse = c1.selectbox("Majuscules / minuscules", ['Première Lettre En Majuscule', 'minuscules', 'MAJUSCULES', 'ne pas changer'])
        tirets = c2.checkbox("Remplacer '-' et '_' par un espace (ex : Credit-Card → Credit Card)", value=True)

        if len(colonnes) > 0:
            exemple = colonnes[0]
            avant = df[exemple].dropna().unique()[:15]
            apercu = pd.DataFrame({'avant': avant, 'après': [nt.nettoyer_texte(v, casse, tirets) for v in avant]})
            st.write(f"Aperçu sur **{exemple}** :")
            st.dataframe(apercu, hide_index=True)

            if st.button("Uniformiser", key='btn_unif'):
                appliquer(nt.uniformiser_texte(df, colonnes, casse, tirets),
                          f"Texte uniformisé ({casse}) pour : {', '.join(colonnes)}")

    st.divider()

    # --- conversion en nombres
    st.subheader("3. Convertir le texte en nombres")
    st.caption("Exemple : '$7,525.63' → 7525.63 | '16122.71 DA' → 16122.71 | '15%' → 0.15 | ' 42 ' → 42")
    presque = nt.colonnes_presque_numeriques(df)
    if len(presque) == 0:
        st.success("Aucune colonne texte ne ressemble à une colonne numérique.")
    else:
        for c in presque:
            st.markdown(f"- **{c}** : {presque[c]}% des valeurs sont convertibles en nombre")
    colonnes = st.multiselect("Colonnes à convertir", texte, default=list(presque.keys()), key='num_cols')
    if len(colonnes) > 0:
        exemple = colonnes[0]
        avant = df[exemple].dropna().unique()[:15]
        st.write(f"Aperçu sur **{exemple}** :")
        st.dataframe(pd.DataFrame({'avant': [str(v) for v in avant], 'après': [nt.convertir_nombre(v) for v in avant]}),
                     hide_index=True)
        if st.button("Convertir en nombres", key='btn_num'):
            nouveau = nt.convertir_colonnes_numeriques(df, colonnes)
            echecs = int(nouveau[colonnes].isnull().sum().sum() - df[colonnes].isnull().sum().sum())
            appliquer(nouveau, f"Conversion en nombres de : {', '.join(colonnes)} ({echecs} valeurs non convertibles → manquantes)")

    st.divider()

    # --- dates
    st.subheader("4. Convertir une colonne de dates")
    st.caption("La date est découpée en année, mois, jour et jour de la semaine (des nombres que les modèles peuvent utiliser). "
               "Formats reconnus : 2024-03-15, 15/03/2024, 15-03-2024, 2024/03/15, 15.03.2024.")
    dates = nt.colonnes_dates_probables(df)
    if len(texte) > 0:
        index_defaut = texte.index(dates[0]) if len(dates) > 0 else 0
        colonne = st.selectbox("Colonne de dates", texte, index=index_defaut)
        garder = st.checkbox("Garder la colonne d'origine", value=False)
        if st.button("Convertir la date", key='btn_date'):
            nouveau, echecs = nt.convertir_date(df, colonne, garder)
            appliquer(nouveau, f"Date '{colonne}' découpée en année / mois / jour / jour de la semaine ({echecs} dates non reconnues)")


# ---------------------------------------------------------------------------
# 3. Colonnes inutiles
# ---------------------------------------------------------------------------
def onglet_colonnes(df):
    st.subheader("Supprimer des colonnes")
    st.caption("Les identifiants (numéro de commande, email, téléphone...) sont différents pour chaque ligne : "
               "un modèle ne peut rien apprendre d'eux, et ils peuvent même le tromper.")
    suggestions = nt.suggestions_colonnes(df)
    if len(suggestions) > 0:
        st.write("**Colonnes conseillées :**")
        for c in suggestions:
            st.markdown(f"- **{c}** : {suggestions[c]}")
    else:
        st.success("Aucune colonne inutile détectée.")

    colonnes = st.multiselect("Colonnes à supprimer", nt.colonnes_donnees(df), default=list(suggestions.keys()))
    if len(colonnes) > 0 and st.button("Supprimer ces colonnes", key='btn_suppr_cols'):
        appliquer(df.drop(columns=colonnes), f"Colonnes supprimées : {', '.join(colonnes)}")


# ---------------------------------------------------------------------------
# 4. Doublons
# ---------------------------------------------------------------------------
def onglet_doublons(df):
    st.subheader("Lignes en double")
    st.caption("À faire **avant** la séparation train/test : sinon une ligne peut se retrouver dans le train et sa copie "
               "dans le test, et le modèle serait testé sur une donnée qu'il a déjà vue.")
    if nt.est_separe(df):
        st.warning("⚠️ Les données sont déjà séparées. Il vaut mieux annuler la séparation, supprimer les doublons, puis refaire la séparation.")

    mode = st.radio("Comparer", ["toutes les colonnes", "seulement certaines colonnes (ex : un identifiant)"], horizontal=True)
    sous_ensemble = nt.colonnes_donnees(df)
    if mode != "toutes les colonnes":
        sous_ensemble = st.multiselect("Colonnes à comparer", nt.colonnes_donnees(df))
        if len(sous_ensemble) == 0:
            st.info("Choisissez au moins une colonne.")
            return

    doublons = df.duplicated(subset=sous_ensemble)
    nb = int(doublons.sum())
    st.metric("Nombre de doublons", nb)

    if nb > 0:
        st.write("Exemples (les lignes identiques sont affichées ensemble) :")
        tous = df[df.duplicated(subset=sous_ensemble, keep=False)]
        tri = sous_ensemble
        st.dataframe(tous.sort_values(by=tri[:3]).head(20))
        if st.button("Supprimer les doublons (garder la première occurrence)", key='btn_doublons'):
            appliquer(df[~doublons], f"{nb} doublons supprimés")
    else:
        st.success("Aucun doublon.")


# ---------------------------------------------------------------------------
# 5. Valeurs invalides
# ---------------------------------------------------------------------------
def onglet_invalides(df):
    numeriques = nt.colonnes_numeriques(df)
    if len(numeriques) == 0:
        st.warning("Aucune colonne numérique. Convertissez d'abord les colonnes dans l'onglet Texte & types.")
        return

    st.subheader("1. Zéros impossibles → valeurs manquantes")
    st.caption("Dans certains datasets (ex : Diabetes Pima) une glycémie, une tension ou un BMI à 0 est impossible : "
               "c'est en réalité une valeur manquante codée par 0.")
    avec_zeros = [c for c in numeriques if (df[c] == 0).sum() > 0]
    if len(avec_zeros) == 0:
        st.success("Aucune colonne ne contient de 0.")
    else:
        infos = pd.DataFrame({'colonne': avec_zeros, 'nombre de 0': [int((df[c] == 0).sum()) for c in avec_zeros]})
        st.dataframe(infos, hide_index=True)
        mots = ['glucose', 'pressure', 'bmi', 'insulin', 'skin', 'weight', 'height', 'poids', 'taille', 'tension']
        defaut = [c for c in avec_zeros if any(m in c.lower() for m in mots)]
        colonnes = st.multiselect("Colonnes où 0 veut dire « manquant »", avec_zeros, default=defaut)
        if len(colonnes) > 0 and st.button("Remplacer les 0 par des valeurs manquantes", key='btn_zeros'):
            nouveau, total = nt.zeros_en_manquants(df, colonnes)
            appliquer(nouveau, f"{total} zéros remplacés par des valeurs manquantes dans : {', '.join(colonnes)}")

    st.divider()

    st.subheader("2. Règle de validité (minimum / maximum)")
    st.caption("Exemples : une quantité ne peut pas être négative, une note de satisfaction est entre 1 et 5, "
               "une remise est entre 0 et 1.")
    colonne = st.selectbox("Colonne", numeriques, key='regle_col')
    x = df[colonne]
    c1, c2, c3 = st.columns(3)
    c1.metric("Minimum actuel", round(float(x.min()), 4) if x.notnull().any() else '-')
    c2.metric("Médiane", round(float(x.median()), 4) if x.notnull().any() else '-')
    c3.metric("Maximum actuel", round(float(x.max()), 4) if x.notnull().any() else '-')

    c1, c2 = st.columns(2)
    mini = c1.number_input("Valeur minimale acceptée", value=float(x.min()) if x.notnull().any() else 0.0,
                           key=f'mini_{colonne}', format="%.4f")
    maxi = c2.number_input("Valeur maximale acceptée", value=float(x.max()) if x.notnull().any() else 0.0,
                           key=f'maxi_{colonne}', format="%.4f")
    action = st.radio("Que faire des valeurs invalides ?", ["les remplacer par une valeur manquante", "supprimer les lignes"],
                      horizontal=True)

    invalides = nt.masque_invalides(df, colonne, mini, maxi)
    nb = int(invalides.sum())
    st.write(f"**{nb}** valeur(s) en dehors de [{mini}, {maxi}]")
    if nb > 0:
        st.write("Valeurs invalides trouvées :", sorted(x[invalides].unique().tolist())[:20])
        if st.button("Appliquer la règle", key='btn_regle'):
            choix = 'manquante' if action.startswith('les remplacer') else 'supprimer'
            nouveau, nb = nt.appliquer_regle(df, colonne, mini, maxi, choix)
            appliquer(nouveau, f"Règle {colonne} ∈ [{mini}, {maxi}] : {nb} valeurs invalides ({action})")


# ---------------------------------------------------------------------------
# 6. Séparation train / test
# ---------------------------------------------------------------------------
def message_statistiques(df):
    # petit rappel affiché dans les onglets qui calculent des statistiques
    if nt.est_separe(df):
        st.success("✂️ Données séparées : les statistiques (moyenne, médiane, bornes...) sont calculées **sur le train "
                   "seulement**, puis appliquées au train et au test.")
    else:
        st.warning("⚠️ Les données ne sont pas encore séparées : les statistiques seront calculées sur **toutes** les lignes, "
                   "test compris (petite fuite de données). Conseillé : faites d'abord l'étape **✂️ Séparation train/test**.")


def onglet_separation(df):
    st.subheader("Séparation en ensemble d'apprentissage (train) et de test")
    st.markdown("""
**Pourquoi séparer maintenant et pas juste avant le modèle ?**

Les étapes suivantes calculent des **statistiques** : la médiane pour remplir les valeurs manquantes, les bornes IQR
pour les valeurs aberrantes, la moyenne et l'écart-type pour la normalisation.
Si on les calcule sur toutes les données, le **test influence le train** : c'est une **fuite de données**
et les scores obtenus sont trop optimistes.

Après la séparation, ces statistiques sont calculées **sur le train seulement**, puis appliquées au train **et** au test,
exactement comme pour un nouveau patient qui arriverait demain.

| Avant la séparation (pas de statistiques) | Après la séparation (statistiques du train) |
|---|---|
| Texte & types, Colonnes, **Doublons**, Valeurs invalides | Valeurs manquantes, Valeurs aberrantes, Encodage, Normalisation |
""")

    # avertissements sur l'ordre des étapes
    faites_avant = [e for e in st.session_state.etapes if any(mot in e for mot in ETAPES_AVEC_STATS)]
    if len(faites_avant) > 0 and not nt.est_separe(df):
        st.warning("⚠️ Ces étapes ont déjà été faites **sans** séparation (sur toutes les lignes) :\n\n"
                   + '\n'.join(['- ' + e for e in faites_avant])
                   + "\n\nPour une démarche correcte : annulez-les (onglet Historique), séparez, puis refaites-les.")
    nb_doublons = int(df.duplicated(subset=nt.colonnes_donnees(df)).sum())
    if nb_doublons > 0:
        st.warning(f"⚠️ Il reste {nb_doublons} doublons. Supprimez-les **avant** de séparer.")

    if nt.est_separe(df):
        nb_train = int((df[nt.COL_ENSEMBLE] == 'train').sum())
        nb_test = int((df[nt.COL_ENSEMBLE] == 'test').sum())
        st.success(f"Données déjà séparées : **{nb_train}** lignes de train et **{nb_test}** lignes de test "
                   f"({nb_test / len(df) * 100:.1f}% de test).")
        cible = st.session_state.get('cible_separation')
        if cible and cible in df.columns:
            st.write(f"Proportions des classes de **{cible}** (elles doivent être presque identiques) :")
            proportions = pd.crosstab(df[cible], df[nt.COL_ENSEMBLE], normalize='columns') * 100
            st.dataframe(proportions.round(1).astype(str) + ' %')
        if st.button("Supprimer la séparation (pour la refaire)", key='btn_annuler_sep'):
            appliquer(df.drop(columns=[nt.COL_ENSEMBLE]), "Séparation train/test supprimée")
        return

    st.divider()
    pourcentage_test = st.slider("Pourcentage de test", 10, 40, 20, step=5)
    seed = SEED

    candidates = [c for c in nt.colonnes_donnees(df) if 1 < df[c].nunique() <= 20]
    cible = st.selectbox("Variable cible pour garder les proportions des classes (stratification)",
                         ['(aucune : régression ou pas de cible)'] + candidates,
                         help="Pour une classification : chaque classe est mélangée séparément, comme dans le TP3, "
                              "pour avoir la même proportion de chaque classe dans le train et le test.")

    if st.button("✂️ Séparer les données", type='primary', key='btn_separer'):
        if cible.startswith('(aucune'):
            train_idx, test_idx = separer_indices(len(df), pourcentage_test / 100, int(seed))
            st.session_state.cible_separation = None
            detail = "sans stratification"
        else:
            train_idx, test_idx = separer_indices(len(df), pourcentage_test / 100, int(seed), y=df[cible])
            st.session_state.cible_separation = cible
            detail = f"stratifiée sur '{cible}'"
        nouveau = nt.ajouter_separation(df.reset_index(drop=True), train_idx, test_idx)
        appliquer(nouveau, f"Séparation train/test : {len(train_idx)} train / {len(test_idx)} test "
                           f"({pourcentage_test}% de test, {detail}, seed = {int(seed)})")


# ---------------------------------------------------------------------------
# 7. Valeurs manquantes
# ---------------------------------------------------------------------------
def onglet_manquantes(df):
    message_statistiques(df)
    manquantes = df.isnull().sum()
    manquantes = manquantes[manquantes > 0]
    if len(manquantes) == 0:
        st.success("Aucune valeur manquante 👌")
        return

    st.subheader("Colonnes avec des valeurs manquantes")
    tableau = pd.DataFrame({
        'colonne': manquantes.index,
        'type': [nt.type_colonne(df, c) for c in manquantes.index],
        'manquantes': manquantes.values,
        '% manquantes': (manquantes.values / len(df) * 100).round(2),
    })
    st.dataframe(tableau, hide_index=True)
    st.info("💡 Si la **variable cible** (celle à prédire) a des valeurs manquantes, il vaut mieux **supprimer ces lignes** "
            "plutôt que de les remplir : on inventerait la réponse que le modèle doit apprendre.")

    # --- colonnes trop vides
    st.subheader("1. Supprimer les colonnes trop vides")
    seuil = st.slider("Supprimer les colonnes avec plus de ... % de valeurs manquantes", 10, 90, 50, step=5)
    trop_vides = [c for c in manquantes.index if manquantes[c] / len(df) * 100 > seuil]
    st.write("Colonnes concernées :", trop_vides if len(trop_vides) > 0 else "aucune")
    if len(trop_vides) > 0 and st.button("Supprimer ces colonnes", key='btn_vides'):
        nouveau, colonnes = nt.supprimer_colonnes_vides(df, seuil)
        appliquer(nouveau, f"Colonnes avec plus de {seuil}% de manquantes supprimées : {', '.join(colonnes)}")

    # --- colonne par colonne
    st.subheader("2. Traiter une colonne")
    colonne = st.selectbox("Colonne", list(manquantes.index), key='manq_col')
    if nt.type_colonne(df, colonne) == 'numérique':
        methodes = ['médiane', 'moyenne', 'mode (valeur la plus fréquente)', 'valeur fixe', 'supprimer les lignes']
        st.caption("La médiane est conseillée quand il y a des valeurs aberrantes (la moyenne est influencée par elles).")
    else:
        methodes = ['mode (valeur la plus fréquente)', 'valeur fixe', 'supprimer les lignes']
    methode = st.selectbox("Méthode", methodes, key='manq_methode')
    valeur_fixe = None
    if methode == 'valeur fixe':
        defaut = '0' if nt.type_colonne(df, colonne) == 'numérique' else 'Inconnu'
        valeur_fixe = st.text_input("Valeur", value=defaut)
    if st.button("Appliquer à cette colonne", key='btn_manq_col'):
        try:
            nouveau = nt.imputer(df, colonne, methode, valeur_fixe)
            appliquer(nouveau, f"Valeurs manquantes de '{colonne}' : {methode}" + (f" ({valeur_fixe})" if valeur_fixe else ''))
        except ValueError:
            st.error("La valeur fixe doit être un nombre pour une colonne numérique.")

    # --- toutes les colonnes
    st.subheader("3. Traiter toutes les colonnes en une fois")
    c1, c2 = st.columns(2)
    methode_num = c1.selectbox("Colonnes numériques", ['médiane', 'moyenne', 'supprimer les lignes'])
    methode_txt = c2.selectbox("Colonnes texte", ['mode (valeur la plus fréquente)', "valeur fixe 'Inconnu'", 'supprimer les lignes'])
    if st.button("Appliquer à toutes les colonnes", key='btn_manq_tout'):
        nouveau = df.copy()
        for c in manquantes.index:
            if nt.type_colonne(df, c) == 'numérique':
                nouveau = nt.imputer(nouveau, c, methode_num)
            elif methode_txt == "valeur fixe 'Inconnu'":
                nouveau = nt.imputer(nouveau, c, 'valeur fixe', 'Inconnu')
            else:
                nouveau = nt.imputer(nouveau, c, methode_txt)
        appliquer(nouveau, f"Valeurs manquantes de toutes les colonnes : numériques → {methode_num}, texte → {methode_txt}")


# ---------------------------------------------------------------------------
# 7. Valeurs aberrantes
# ---------------------------------------------------------------------------
def onglet_aberrantes(df):
    candidates = colonnes_non_binaires(df)
    if len(candidates) == 0:
        st.warning("Aucune colonne numérique continue.")
        return

    message_statistiques(df)
    if nt.est_separe(df):
        st.caption("Si vous choisissez « supprimer les lignes », seules les lignes du **train** sont supprimées : "
                   "le test représente les données réelles futures, on n'a pas le droit de choisir lesquelles garder. "
                   "Dans le test, les valeurs aberrantes restent (ou sont plafonnées si vous choisissez le plafonnement).")
    st.caption("⚠️ Une valeur aberrante n'est pas forcément une erreur (ex : une très grosse tumeur maligne existe vraiment). "
               "Les erreurs évidentes (quantité = 999, note = 99) se corrigent plutôt avec les **règles de validité**. "
               "Ne traitez pas la variable cible.")

    c1, c2 = st.columns(2)
    methode = c1.radio("Méthode de détection", ['IQR', 'Z-score'], horizontal=True)
    if methode == 'IQR':
        parametre = c2.slider("Facteur k (bornes = Q1 − k·IQR et Q3 + k·IQR)", 1.0, 3.0, 1.5, step=0.5)
    else:
        parametre = c2.slider("Seuil (bornes = moyenne ± seuil × écart-type)", 2.0, 4.0, 3.0, step=0.5)

    # par défaut on ne prend pas les colonnes discrètes (mois, jour, note de 1 à 5...) :
    # parler de valeur aberrante n'a pas de sens pour elles
    continues = [c for c in candidates if not (nt.est_entier(df[c]) and df[c].nunique() <= 31)]
    colonnes = st.multiselect("Colonnes à analyser", candidates, default=continues)
    if len(colonnes) == 0:
        return

    st.dataframe(nt.compter_aberrantes(df, colonnes, methode, parametre), hide_index=True)

    colonne = st.selectbox("Voir le boxplot de", colonnes)
    bas, haut = nt.bornes_aberrantes(nt.lignes_train(df)[colonne], methode, parametre)
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.boxplot(df[colonne].dropna(), vert=False, whis=1.5)
    ax.axvline(bas, color='red', linestyle='--', label='bornes')
    ax.axvline(haut, color='red', linestyle='--')
    ax.set_xlabel(colonne)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    action = st.radio("Traitement", ['plafonner (remplacer par la borne)', 'supprimer les lignes'], horizontal=True)
    if st.button("Traiter les valeurs aberrantes", key='btn_aberr'):
        nouveau = nt.traiter_aberrantes(df, colonnes, methode, parametre, action)
        appliquer(nouveau, f"Valeurs aberrantes ({methode}, paramètre {parametre}) : {action} sur {', '.join(colonnes)}")


# ---------------------------------------------------------------------------
# 8. Encodage
# ---------------------------------------------------------------------------
def suggestion_encodage(nb_categories):
    if nb_categories <= 2:
        return 'Label encoding'
    if nb_categories <= 10:
        return 'One-hot encoding'
    return 'Label encoding'


def onglet_encodage(df):
    texte = nt.colonnes_texte(df)
    if len(texte) == 0:
        st.success("Toutes les colonnes sont déjà numériques.")
        return

    st.markdown("""
- **Label encoding** : chaque catégorie devient un nombre (A→0, B→1, C→2). Simple, mais le modèle peut croire que C > B > A.
  Adapté aux variables à 2 catégories ou avec un ordre (petit < moyen < grand).
- **One-hot encoding** : une colonne 0/1 par catégorie. Pas d'ordre inventé, mais beaucoup de colonnes si beaucoup de catégories.
""")
    st.info("💡 N'encodez pas la **colonne cible** d'une classification : la page Classification s'en occupe et garde les vrais noms des classes.")

    choix = {}
    for c in texte:
        nb = df[c].nunique()
        options = ['ne rien faire', 'Label encoding', 'One-hot encoding']
        suggestion = suggestion_encodage(nb)
        col1, col2 = st.columns([2, 3])
        col1.markdown(f"**{c}** ({nb} catégories)")
        if c == st.session_state.get('cible_separation'):
            suggestion = 'ne rien faire'   # la cible n'est pas encodée ici
            col1.caption("🎯 variable cible choisie à la séparation")
        choix[c] = col2.selectbox("encodage", options, index=options.index(suggestion), key=f'enc_{c}',
                                  label_visibility='collapsed')
        if nb > 20:
            col1.caption("⚠️ beaucoup de catégories, peut-être une colonne à supprimer")

    supprimer_premiere = st.checkbox("One-hot : supprimer la première catégorie (évite une colonne redondante, "
                                     "conseillé pour la régression linéaire)", value=False)

    if st.button("Appliquer l'encodage", key='btn_enc'):
        nouveau = df.copy()
        details = []
        for c in choix:
            if choix[c] == 'Label encoding':
                nouveau, correspondance = nt.encoder_label(nouveau, c)
                details.append(f"{c} (label : " + ', '.join([f'{k}→{v}' for k, v in list(correspondance.items())[:6]])
                               + (', ...' if len(correspondance) > 6 else '') + ")")
            elif choix[c] == 'One-hot encoding':
                nouveau, categories = nt.encoder_onehot(nouveau, c, supprimer_premiere)
                details.append(f"{c} (one-hot : {len(categories)} colonnes)")
        if len(details) > 0:
            appliquer(nouveau, "Encodage : " + ' | '.join(details))


# ---------------------------------------------------------------------------
# 9. Normalisation
# ---------------------------------------------------------------------------
def onglet_normalisation(df):
    candidates = colonnes_non_binaires(df)
    if len(candidates) == 0:
        st.warning("Aucune colonne numérique continue.")
        return

    message_statistiques(df)
    st.info("💡 Ne normalisez pas la **variable cible** d'une régression : les erreurs (RMSE, MAE) ne seraient plus "
            "dans l'unité d'origine. Les arbres de décision (C4.5, CART) n'ont pas besoin de normalisation, "
            "KNN et le clustering (distances) en ont besoin.")

    st.markdown("""
- **Min-Max** : $x' = \\frac{x - min}{max - min}$, les valeurs sont ramenées entre 0 et 1.
- **Z-score** : $x' = \\frac{x - \\mu}{\\sigma}$, moyenne 0 et écart-type 1.
""")
    colonnes = st.multiselect("Colonnes à normaliser", candidates, default=candidates, key='norm_cols')
    methode = st.radio("Méthode", ['Z-score', 'Min-Max'], horizontal=True)
    if len(colonnes) > 0 and st.button("Normaliser", key='btn_norm'):
        appliquer(nt.normaliser(df, colonnes, methode), f"Normalisation {methode} de : {', '.join(colonnes)}")


# ---------------------------------------------------------------------------
# 10. Historique & export
# ---------------------------------------------------------------------------
def onglet_historique(df):
    original = st.session_state.df_original
    c1, c2 = st.columns(2)
    c1.metric("Données d'origine", f"{original.shape[0]} × {original.shape[1]}")
    c2.metric("Données actuelles", f"{df.shape[0]} × {df.shape[1]}",
              delta=f"{df.shape[0] - original.shape[0]} lignes", delta_color='off')

    st.subheader("Étapes appliquées")
    if len(st.session_state.etapes) == 0:
        st.write("Aucune étape pour le moment.")
    for i in range(len(st.session_state.etapes)):
        st.markdown(f"{i + 1}. {st.session_state.etapes[i]}")

    c1, c2 = st.columns(2)
    if c1.button("↩️ Annuler la dernière étape", disabled=len(st.session_state.historique) == 0):
        annuler_derniere_etape()
        st.rerun()
    confirmer = c2.checkbox("Je veux revenir aux données d'origine")
    if c2.button("🔄 Réinitialiser", disabled=not confirmer):
        reinitialiser()
        st.rerun()

    st.subheader("Exporter")
    nom = str(st.session_state.nom_donnees).replace('.csv', '').replace(' ', '_')[:40]
    st.download_button("⬇️ Télécharger les données nettoyées (CSV)", df.to_csv(index=False).encode('utf-8'),
                       file_name=f"{nom}_nettoye.csv", mime='text/csv')


# ---------------------------------------------------------------------------
def render():
    st.header("🧹 Prétraitement")
    if not a_des_donnees():
        st.info("Chargez d'abord un jeu de données dans la page **Chargement**.")
        return

    df = st.session_state.df
    afficher_message_succes()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Lignes", df.shape[0])
    c2.metric("Colonnes", len(nt.colonnes_donnees(df)))
    c3.metric("Valeurs manquantes", int(df.isnull().sum().sum()))
    c4.metric("Doublons", int(df.duplicated(subset=nt.colonnes_donnees(df)).sum()))
    if nt.est_separe(df):
        nb_train = int((df[nt.COL_ENSEMBLE] == 'train').sum())
        c5.metric("Train / Test", f"{nb_train} / {len(df) - nb_train}")
    else:
        c5.metric("Train / Test", "non séparé")

    onglet = st.radio("Étape", ONGLETS, horizontal=True, key='onglet_pretraitement', label_visibility='collapsed')
    st.divider()

    if onglet == "Aperçu":
        onglet_apercu(df)
    elif onglet == "Texte & types":
        onglet_texte(df)
    elif onglet == "Colonnes":
        onglet_colonnes(df)
    elif onglet == "Doublons":
        onglet_doublons(df)
    elif onglet == "Valeurs invalides":
        onglet_invalides(df)
    elif onglet == "✂️ Séparation train/test":
        onglet_separation(df)
    elif onglet == "Valeurs manquantes":
        onglet_manquantes(df)
    elif onglet == "Valeurs aberrantes":
        onglet_aberrantes(df)
    elif onglet == "Encodage":
        onglet_encodage(df)
    elif onglet == "Normalisation":
        onglet_normalisation(df)
    else:
        onglet_historique(df)
