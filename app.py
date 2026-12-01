# MineIt - Load it. Clean it. Mine it.
# Projet Fouille de Données 2
# Lancer avec : streamlit run app.py

import streamlit as st

from src.etat import init_etat, a_des_donnees
from src import chargement, pretraitement, visualisation, classification, regression, clustering, comparaison

st.set_page_config(page_title="MineIt", page_icon="⛏️", layout="wide")
init_etat()

PAGES = {
    "📂 Chargement": chargement,
    "🧹 Prétraitement": pretraitement,
    "📊 Visualisation": visualisation,
    "🤖 Classification": classification,
    "📈 Régression": regression,
    "🔵 Clustering": clustering,
    "🏆 Comparaison": comparaison,
}

with st.sidebar:
    st.title("⛏️ MineIt")
    st.caption("Load it. Clean it. Mine it.  \nProjet Fouille de Données 2")
    page = st.radio("Menu", list(PAGES.keys()), label_visibility='collapsed')

    st.divider()
    if a_des_donnees():
        df = st.session_state.df
        st.markdown(f"**Données :** {st.session_state.nom_donnees}")
        st.caption(f"{df.shape[0]} lignes × {df.shape[1]} colonnes")
        st.caption(f"{int(df.isnull().sum().sum())} valeurs manquantes")
        st.caption(f"{len(st.session_state.etapes)} étape(s) de prétraitement")
        st.caption(f"{len(st.session_state.resultats)} modèle(s) entraîné(s)")
    else:
        st.caption("Aucune donnée chargée")

# chaque page est un fichier dans src/ qui a une fonction render()
PAGES[page].render()
