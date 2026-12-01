# Page 5 : régression
# Chaque algorithme est dans son propre fichier (dossier src/algorithmes/) :
#   regression_lineaire_simple.py, regression_lineaire_multiple.py
# Cette page fait ce qui est commun à tous : choix des données, séparation train/test,
# mesures (MSE, RMSE, MAE, R², programmées à la main, TP4).

import numpy as np
import streamlit as st

from src import nettoyage as nt
from src.mesures import SEED, separer_indices, mesures_regression, calculer_mesures
from src.etat import a_des_donnees
from src.algorithmes import regression_lineaire_simple, regression_lineaire_multiple

# nom affiché -> fichier de l'algorithme
ALGORITHMES = {
    regression_lineaire_simple.NOM: regression_lineaire_simple,
    regression_lineaire_multiple.NOM: regression_lineaire_multiple,
}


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
        'source': source, 'nb_sans_cible': nb_sans_cible,
    }


# ---------------------------------------------------------------------------
# Entraînement (commun à tous les algorithmes)
# ---------------------------------------------------------------------------
def entrainer(nom_modele, p, donnees, features):
    # le fichier de l'algorithme entraîne le modèle et renvoie ses prédictions ; ici on calcule les mesures
    r = ALGORITHMES[nom_modele].entrainer(p, donnees, features)
    y_train, y_test = donnees['y_train'], donnees['y_test']
    return {
        'algo': nom_modele, 'nom_court': r['nom_court'], 'description': r['description'], 'modele': r['modele'],
        'extras': r['extras'], 'y_test': y_test, 'y_pred': r['y_pred'], 'y_train': y_train,
        'y_pred_train': r['y_pred_train'],
        'mesures_test': mesures_regression(y_test, r['y_pred']),
        'mesures_train': mesures_regression(y_train, r['y_pred_train']),
        'features': r['utilisees'], 'source': donnees['source'],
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

    # ce qui est propre à l'algorithme (la droite, les coefficients...)
    ALGORITHMES[res['algo']].afficher(res, cible, features)

    afficher_seuil(res, cible)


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
    nom_modele = st.radio("Algorithme", list(ALGORITHMES), horizontal=True)
    p = ALGORITHMES[nom_modele].parametres(donnees, features)

    if st.button("🚀 Entraîner et évaluer", type='primary'):
        with st.spinner("Entraînement en cours..."):
            res = entrainer(nom_modele, p, donnees, features)
        enregistrer_resultat(res, cible)
        res['signature'] = (st.session_state.nom_donnees, len(st.session_state.etapes), cible, tuple(features))
        st.session_state.res_regression = res

    res = st.session_state.get('res_regression')
    signature = (st.session_state.nom_donnees, len(st.session_state.etapes), cible, tuple(features))
    if res is not None and res.get('signature') == signature and res.get('algo') in ALGORITHMES:
        st.divider()
        afficher_resultats(res, cible, features)
        st.caption("✅ Résultat enregistré pour la page **Comparaison**.")
