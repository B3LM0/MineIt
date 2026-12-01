# Gestion des données gardées en mémoire pendant l'utilisation de l'application
# (Streamlit relance tout le script à chaque clic, donc on garde les données dans st.session_state)

import streamlit as st

# nombre maximum d'étapes qu'on peut annuler (pour ne pas utiliser trop de mémoire)
MAX_HISTORIQUE = 15


def init_etat():
    if 'df' not in st.session_state:
        st.session_state.df = None             # données actuelles (après les traitements)
        st.session_state.df_original = None    # données telles qu'elles ont été importées
        st.session_state.nom_donnees = None
        st.session_state.historique = []       # liste de {'message': ..., 'df_avant': ...}
        st.session_state.etapes = []           # liste des messages de toutes les étapes appliquées
        st.session_state.resultats = []        # résultats des modèles (pour la comparaison)


def a_des_donnees():
    return st.session_state.df is not None


def charger_nouvelles_donnees(df, nom):
    st.session_state.df = df.copy()
    st.session_state.df_original = df.copy()
    st.session_state.nom_donnees = nom
    st.session_state.historique = []
    st.session_state.etapes = []
    st.session_state.resultats = []
    st.session_state.cible_separation = None


def appliquer_etape(nouveau_df, message):
    # on garde l'ancienne version pour pouvoir annuler
    st.session_state.historique.append({'message': message, 'df_avant': st.session_state.df.copy()})
    if len(st.session_state.historique) > MAX_HISTORIQUE:
        st.session_state.historique.pop(0)

    st.session_state.df = nouveau_df.reset_index(drop=True)
    st.session_state.etapes.append(message)
    st.session_state.message_succes = message


def annuler_derniere_etape():
    if len(st.session_state.historique) == 0:
        return False
    derniere = st.session_state.historique.pop()
    st.session_state.df = derniere['df_avant']
    st.session_state.etapes.append("Annulation : " + derniere['message'])
    return True


def reinitialiser():
    st.session_state.df = st.session_state.df_original.copy()
    st.session_state.historique = []
    st.session_state.etapes = []
    st.session_state.resultats = []
    st.session_state.cible_separation = None


def afficher_message_succes():
    # affiche le message de la dernière étape appliquée (une seule fois)
    if st.session_state.get('message_succes'):
        st.success("✅ " + st.session_state.message_succes)
        st.session_state.message_succes = None
