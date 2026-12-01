# Naïve Bayes (gaussien ou multinomial) - classification
# Principe : pour chaque classe on calcule P(classe) × produit des P(x_i | classe), en supposant les variables
# indépendantes entre elles (hypothèse « naïve »), et on choisit la classe la plus probable.

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.naive_bayes import GaussianNB, MultinomialNB

from src.mesures import normaliser_minmax

NOM = 'Naïve Bayes'


def parametres(donnees, classes, positive):
    st.markdown("**Principe :** on calcule pour chaque classe $P(classe) \\times \\prod P(x_i | classe)$ en supposant "
                "les variables **indépendantes** entre elles (hypothèse « naïve »), et on choisit la classe la plus probable.")
    version = st.radio("Version", ['Gaussienne', 'Multinomiale'], horizontal=True)
    if version == 'Gaussienne':
        st.caption("Suppose que chaque variable suit une loi normale dans chaque classe. Adaptée aux variables continues. "
                   "Pas besoin de normalisation.")
    else:
        st.caption("Faite pour des comptages (nombre de mots dans un texte). N'accepte pas les valeurs négatives : "
                   "les données sont ramenées entre 0 et 1 (Min-Max, statistiques du train), comme dans le TP2.")
    return {'version': version}


def creer_modele(p, X_train, X_test, y_train, features, classes, positive):
    if p['version'] == 'Gaussienne':
        modele = GaussianNB()
        nom_court = 'Naïve Bayes gaussien'
    else:
        X_train, X_test = normaliser_minmax(X_train, X_test)
        modele = MultinomialNB()
        nom_court = 'Naïve Bayes multinomial'
    return modele, X_train, X_test, nom_court, p['version'], {}


def afficher(res):
    modele = res['modele']
    st.subheader("Ce que le modèle a appris")
    st.write("**Probabilités a priori des classes** P(classe) :")
    priors = np.exp(modele.class_log_prior_) if hasattr(modele, 'class_log_prior_') else modele.class_prior_
    st.dataframe(pd.DataFrame({'classe': modele.classes_, 'P(classe)': np.round(priors, 4)}), hide_index=True)
