# Page 1 : chargement du jeu de données (fichier de l'utilisateur ou exemple)

import os
import io
import csv
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris, load_breast_cancer, load_wine, load_diabetes

from src.etat import charger_nouvelles_donnees, a_des_donnees

DOSSIER_DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

EXEMPLES = {
    "Diabetes Pima (classification, zéros = valeurs manquantes)": "diabetes_pima.csv",
    "Commandes clients (données très sales, 25 000 lignes)": "commandes_sales.csv",
    "Patients santé (classification, valeurs manquantes)": "patients_sante.csv",
    "Iris (classification 3 classes)": "iris",
    "Breast Cancer (classification binaire, TP5)": "breast_cancer",
    "Wine (classification 3 classes)": "wine",
    "Diabetes sklearn (régression, TP4)": "diabetes_regression",
}


def detecter_separateur(texte):
    # on regarde les premières lignes et on garde le séparateur qui donne le plus de colonnes
    lignes = texte.splitlines()[:20]
    meilleur = ','
    meilleur_nb = 0
    for sep in [',', ';', '\t', '|']:
        nb_colonnes = [ligne.count(sep) for ligne in lignes if ligne.strip() != '']
        if len(nb_colonnes) == 0:
            continue
        # le bon séparateur apparait le même nombre de fois sur chaque ligne
        nb = min(nb_colonnes)
        if nb > meilleur_nb:
            meilleur_nb = nb
            meilleur = sep
    return meilleur


def decoder_texte(contenu_bytes):
    # on essaie plusieurs encodages (les fichiers français sont souvent en latin-1)
    for encodage in ['utf-8-sig', 'utf-8', 'latin-1']:
        try:
            return contenu_bytes.decode(encodage), encodage
        except UnicodeDecodeError:
            pass
    return contenu_bytes.decode('latin-1', errors='replace'), 'latin-1'


def lire_csv(contenu_bytes):
    texte, encodage_utilise = decoder_texte(contenu_bytes)
    sep = detecter_separateur(texte)
    df = pd.read_csv(io.StringIO(texte), sep=sep)
    return df, sep, encodage_utilise


# ---------------------------------------------------------------------------
# Fichiers ARFF (format de Weka)
# Exemple :
#   @relation diabete
#   @attribute age numeric
#   @attribute class {tested_negative, tested_positive}
#   @data
#   50, tested_positive
# ---------------------------------------------------------------------------
def decouper_ligne(ligne):
    # découpe "a, 'New York', b" en ['a', 'New York', 'b'] en respectant les guillemets
    guillemet = "'" if "'" in ligne else '"'
    # escapechar : dans un ARFF une apostrophe dans un texte s'écrit \' (ex : 'it\'s fine')
    morceaux = next(csv.reader([ligne], quotechar=guillemet, escapechar='\\', skipinitialspace=True))
    return [m.strip() for m in morceaux]


def lire_attribut(ligne):
    # "@attribute 'nom avec espaces' {a,b}" -> ('nom avec espaces', '{a,b}')
    reste = ligne[len('@attribute'):].strip()
    if reste[0] in ["'", '"']:
        fin = reste.index(reste[0], 1)
        nom = reste[1:fin]
        type_attr = reste[fin + 1:].strip()
    else:
        morceaux = reste.split(None, 1)
        nom = morceaux[0]
        type_attr = morceaux[1].strip() if len(morceaux) > 1 else 'string'
    return nom, type_attr


def lire_arff(contenu_bytes):
    texte, encodage = decoder_texte(contenu_bytes)
    noms = []
    types = []
    lignes_donnees = []
    dans_donnees = False

    for ligne in texte.splitlines():
        ligne = ligne.strip()
        if ligne == '' or ligne.startswith('%'):   # ligne vide ou commentaire
            continue
        if not dans_donnees:
            minuscule = ligne.lower()
            if minuscule.startswith('@attribute'):
                nom, type_attr = lire_attribut(ligne)
                noms.append(nom)
                types.append(type_attr)
            elif minuscule.startswith('@data'):
                dans_donnees = True
        else:
            if ligne.startswith('{'):
                raise ValueError("Le format ARFF « sparse » ({0 x, 3 y}) n'est pas pris en charge.")
            valeurs = decouper_ligne(ligne)
            if len(valeurs) != len(noms):
                raise ValueError(f"Une ligne a {len(valeurs)} valeurs au lieu de {len(noms)} : {ligne[:80]}")
            lignes_donnees.append(valeurs)

    if len(noms) == 0:
        raise ValueError("Aucun @attribute trouvé : ce n'est pas un fichier ARFF valide.")

    df = pd.DataFrame(lignes_donnees, columns=noms)
    df = df.replace('?', np.nan)   # dans un ARFF, '?' veut dire valeur manquante

    # les attributs numeric / real / integer deviennent des nombres
    for nom, type_attr in zip(noms, types):
        if type_attr.lower().split()[0] in ['numeric', 'real', 'integer']:
            df[nom] = pd.to_numeric(df[nom], errors='coerce')
    return df, encodage


def lire_fichier(fichier):
    nom = fichier.name.lower()
    if nom.endswith('.arff'):
        df, encodage = lire_arff(fichier.getvalue())
        info = f"Fichier ARFF (Weka) | encodage : {encodage}"
    elif nom.endswith('.csv') or nom.endswith('.txt'):
        df, sep, encodage = lire_csv(fichier.getvalue())
        noms_sep = {',': 'virgule', ';': 'point-virgule', '\t': 'tabulation', '|': 'barre |'}
        info = f"Séparateur détecté : {noms_sep[sep]} | encodage : {encodage}"
    else:
        df = pd.read_excel(fichier)
        info = "Fichier Excel"
    return df, info


def charger_exemple(nom_exemple):
    source = EXEMPLES[nom_exemple]

    if source.endswith('.csv'):
        with open(os.path.join(DOSSIER_DATA, source), 'rb') as f:
            df, sep, enc = lire_csv(f.read())
        return df

    if source == 'diabetes_regression':
        data = load_diabetes(scaled=False)
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        return df

    if source == 'iris':
        data = load_iris()
    elif source == 'breast_cancer':
        data = load_breast_cancer()
    else:
        data = load_wine()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['classe'] = [str(data.target_names[i]) for i in data.target]
    return df


def render():
    st.header("📂 Chargement des données")

    choix = st.radio("Source des données", ["Importer un fichier", "Utiliser un jeu de données d'exemple"],
                     horizontal=True)

    if choix == "Importer un fichier":
        fichier = st.file_uploader("Fichier CSV, Excel ou ARFF (Weka)", type=['csv', 'txt', 'xlsx', 'xls', 'arff'])
        if fichier is not None:
            # on recharge seulement si c'est un nouveau fichier
            if st.session_state.nom_donnees != fichier.name:
                try:
                    df, info = lire_fichier(fichier)
                    charger_nouvelles_donnees(df, fichier.name)
                    st.success(f"Fichier chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes. {info}")
                except Exception as e:
                    st.error(f"Impossible de lire le fichier : {e}")
    else:
        nom_exemple = st.selectbox("Jeu de données", list(EXEMPLES.keys()))
        if st.button("Charger cet exemple", type="primary"):
            df = charger_exemple(nom_exemple)
            charger_nouvelles_donnees(df, nom_exemple)
            st.success(f"Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes.")

    if a_des_donnees():
        df = st.session_state.df
        st.subheader(f"Aperçu : {st.session_state.nom_donnees}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lignes", df.shape[0])
        c2.metric("Colonnes", df.shape[1])
        c3.metric("Valeurs manquantes", int(df.isnull().sum().sum()))
        c4.metric("Doublons", int(df.duplicated().sum()))
        st.dataframe(df.head(20))
        st.info("👉 Passez à la page **Prétraitement** pour analyser et nettoyer les données.")
