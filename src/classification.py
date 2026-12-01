# Page 4 : classification
# Chaque algorithme est dans son propre fichier (dossier src/algorithmes/) :
#   knn.py, naive_bayes.py, arbre_decision.py
# Cette page fait ce qui est commun à tous : choix des données, séparation train/test, entraînement,
# mesures (Accuracy, Precision, Recall, F1) et affichage des résultats.
# La séparation, la normalisation et les mesures sont programmées à la main dans mesures.py (reprises des TPs).

import numpy as np
import pandas as pd
import streamlit as st

from src import nettoyage as nt
from src.mesures import SEED, separer_indices, calculer_mesures
from src.etat import a_des_donnees
from src.algorithmes import knn, naive_bayes, arbre_decision

# nom affiché -> fichier de l'algorithme
ALGORITHMES = {
    knn.NOM: knn,
    naive_bayes.NOM: naive_bayes,
    arbre_decision.NOM: arbre_decision,
}


# ---------------------------------------------------------------------------
# Préparation des données
# ---------------------------------------------------------------------------
def cibles_possibles(df):
    # une cible de classification a peu de valeurs différentes (des classes)
    return [c for c in nt.colonnes_donnees(df) if 1 < df[c].nunique() <= 20]


def etiquettes(serie):
    # on garde les classes sous forme de texte ("0", "1", "maligne"...) pour les afficher proprement
    if pd.api.types.is_numeric_dtype(serie) and nt.est_entier(serie):
        return serie.astype(int).astype(str)
    return serie.astype(str)


def preparer_donnees(df, cible, features):
    nb_sans_cible = int(df[cible].isnull().sum())
    df = df[df[cible].notnull()].reset_index(drop=True)
    y = np.array(etiquettes(df[cible]))
    X = df[features].values.astype(float)

    if nt.est_separe(df):
        est_train = (df[nt.COL_ENSEMBLE] == 'train').values
        train_idx = np.where(est_train)[0]
        test_idx = np.where(~est_train)[0]
        source = "séparation faite dans le Prétraitement"
    else:
        train_idx, test_idx = separer_indices(len(df), 0.2, SEED, y)
        source = f"séparation automatique : 20 % de test, stratifiée sur {cible}, seed = {SEED}"

    return {
        'X_train': X[train_idx], 'X_test': X[test_idx],
        'y_train': y[train_idx], 'y_test': y[test_idx],
        'source': source, 'nb_sans_cible': nb_sans_cible,
    }


def classe_positive_par_defaut(classes, y):
    if sorted(classes) == ['0', '1']:
        return '1'
    # sinon la classe la plus rare (c'est souvent celle qu'on veut détecter : malade, fraude...)
    compte = pd.Series(y).value_counts()
    return compte.index[-1]


# ---------------------------------------------------------------------------
# Entraînement (commun à tous les algorithmes)
# ---------------------------------------------------------------------------
def entrainer(nom_modele, p, donnees, features, classes, positive):
    algo = ALGORITHMES[nom_modele]
    y_train, y_test = donnees['y_train'], donnees['y_test']

    # 1. le fichier de l'algorithme crée le modèle (et normalise les données s'il en a besoin)
    modele, X_train, X_test, nom_court, description, extras = algo.creer_modele(
        p, donnees['X_train'], donnees['X_test'], y_train, features, classes, positive)

    # 2. entraînement
    modele.fit(X_train, y_train)

    # 3. prédictions et mesures
    y_pred = modele.predict(X_test)
    y_pred_train = modele.predict(X_train)

    return {
        'algo': nom_modele, 'nom_court': nom_court, 'description': description, 'modele': modele, 'extras': extras,
        'y_test': y_test, 'y_pred': y_pred, 'classes': classes, 'positive': positive,
        'mesures_test': calculer_mesures(y_test, y_pred, classes, positive),
        'mesures_train': calculer_mesures(y_train, y_pred_train, classes, positive),
        'features': features, 'source': donnees['source'],
    }


def enregistrer_resultat(res, cible):
    # on garde le résultat pour la page Comparaison (on remplace s'il existe déjà le même modèle)
    ligne = {'Tâche': 'Classification', 'Modèle': res['nom_court'], 'Paramètres': res['description'], 'Cible': cible}
    for m in res['mesures_test']:
        ligne[m] = res['mesures_test'][m]
    ligne['Accuracy train'] = res['mesures_train']['Accuracy']
    ligne['Lignes de test'] = len(res['y_test'])
    ligne['Séparation'] = res['source']
    st.session_state.resultats = [r for r in st.session_state.resultats
                                  if not (r['Modèle'] == ligne['Modèle'] and r['Paramètres'] == ligne['Paramètres']
                                          and r['Cible'] == cible)]
    st.session_state.resultats.append(ligne)


# ---------------------------------------------------------------------------
# Affichage des résultats (commun à tous les algorithmes)
# ---------------------------------------------------------------------------
def afficher_resultats(res, cible):
    st.header(f"Résultats : {res['nom_court']}")
    st.caption(f"{res['description']} | {res['source']} | {len(res['y_test'])} lignes de test")

    m = res['mesures_test']
    if res['positive'] is not None:
        st.write(f"Precision, Recall et F1 calculés pour la **classe positive : {res['positive']}**")
    else:
        st.write("Precision, Recall et F1 : **moyenne des classes** (macro), car il y a plus de 2 classes")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['Accuracy']:.4f}")
    c2.metric("Precision", f"{m['Precision']:.4f}")
    c3.metric("Recall", f"{m['Recall']:.4f}")
    c4.metric("F1-score", f"{m['F1-score']:.4f}")

    classes_predites = sorted(set(res['y_pred']))
    if len(classes_predites) == 1:
        st.warning(f"⚠️ Le modèle prédit **toujours la même classe** ({classes_predites[0]}). Il n'a rien appris d'utile : "
                   "l'accuracy correspond juste à la proportion de cette classe. Ce modèle n'est pas adapté à ces données "
                   "(ex : Naïve Bayes multinomial est fait pour des comptages, pas pour des mesures continues).")

    acc_train = res['mesures_train']['Accuracy']
    ecart = acc_train - m['Accuracy']
    st.write(f"Accuracy sur le **train** : {acc_train:.4f} | sur le **test** : {m['Accuracy']:.4f}")
    if ecart > 0.1:
        st.warning(f"⚠️ Le modèle est bien meilleur sur le train que sur le test (écart {ecart:.2f}) : "
                   "signe de **surapprentissage** (il apprend par cœur au lieu de généraliser).")

    # ce qui est propre à l'algorithme (l'arbre dessiné, les probabilités de Naïve Bayes...)
    ALGORITHMES[res['algo']].afficher(res)


# ---------------------------------------------------------------------------
def render():
    st.header("🤖 Classification")
    if not a_des_donnees():
        st.info("Chargez d'abord un jeu de données dans la page **Chargement**.")
        return
    df = st.session_state.df

    # --- 1. données
    st.subheader("1. Données")
    cibles = cibles_possibles(df)
    if len(cibles) == 0:
        st.warning("Aucune colonne ne peut servir de classe (il faut une colonne avec 2 à 20 valeurs différentes).")
        return
    cible_defaut = st.session_state.get('cible_separation')
    index_defaut = cibles.index(cible_defaut) if cible_defaut in cibles else len(cibles) - 1
    cible = st.selectbox("Variable cible (classe à prédire)", cibles, index=index_defaut)

    numeriques = [c for c in nt.colonnes_numeriques(df) if c != cible]
    texte = [c for c in nt.colonnes_texte(df) if c != cible]
    if len(texte) > 0:
        st.warning(f"Colonnes texte non utilisables par les modèles (à encoder dans le Prétraitement) : {', '.join(texte)}")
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
                 "Traitez-les dans **Prétraitement → Valeurs manquantes** (les modèles n'acceptent pas les cases vides).")
        return

    donnees = preparer_donnees(df, cible, features)
    classes = sorted(set(donnees['y_train']) | set(donnees['y_test']))
    if len(set(donnees['y_train'])) < 2:
        st.error("Le train ne contient qu'une seule classe.")
        return

    if nt.est_separe(df):
        st.success(f"✂️ {donnees['source']} : {len(donnees['y_train'])} train / {len(donnees['y_test'])} test.")
    else:
        st.info(f"ℹ️ {donnees['source']} : {len(donnees['y_train'])} train / {len(donnees['y_test'])} test. "
                "(Pour que les valeurs manquantes et la normalisation utilisent aussi le train seulement, "
                "faites la séparation dans le Prétraitement.)")
    if donnees['nb_sans_cible'] > 0:
        st.caption(f"{donnees['nb_sans_cible']} lignes sans valeur de cible ont été ignorées.")

    compte = pd.Series(donnees['y_train']).value_counts()
    st.write("Classes dans le train : " + ' | '.join([f"**{c}** : {compte[c]}" for c in compte.index]))

    positive = None
    if len(classes) == 2:
        defaut = classe_positive_par_defaut(classes, donnees['y_train'])
        positive = st.selectbox("Classe positive (celle qu'on veut détecter : malade, fraude...)", classes,
                                index=classes.index(defaut))

    # --- 2. modèle
    st.subheader("2. Modèle")
    nom_modele = st.radio("Algorithme", list(ALGORITHMES), horizontal=True)
    p = ALGORITHMES[nom_modele].parametres(donnees, classes, positive)

    if st.button("🚀 Entraîner et évaluer", type='primary'):
        with st.spinner("Entraînement en cours..."):
            res = entrainer(nom_modele, p, donnees, features, classes, positive)
        enregistrer_resultat(res, cible)
        # la signature permet de ne plus afficher un ancien résultat si les données ont changé
        res['signature'] = (st.session_state.nom_donnees, len(st.session_state.etapes), cible, tuple(features))
        st.session_state.res_classif = res

    res = st.session_state.get('res_classif')
    signature = (st.session_state.nom_donnees, len(st.session_state.etapes), cible, tuple(features))
    if res is not None and res.get('signature') == signature and res.get('algo') in ALGORITHMES:
        st.divider()
        afficher_resultats(res, cible)
        st.caption("✅ Résultat enregistré pour la page **Comparaison**.")
