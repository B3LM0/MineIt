# Page 6 : clustering
# Chaque algorithme est dans son propre fichier (dossier src/algorithmes/) :
#   kmeans.py, kmedoids.py, dbscan.py, agnes.py, diana.py
# Cette page fait ce qui est commun à tous : choix des variables, normalisation, choix de k (coude + silhouette),
# silhouette, profil des clusters, projection ACP, pureté.
# Apprentissage NON supervisé : pas de cible, pas de séparation train/test.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src import nettoyage as nt
from src import clustering_calculs as cc
from src.etat import a_des_donnees
from src.algorithmes import kmeans, kmedoids, dbscan, agnes, diana

# nom affiché -> fichier de l'algorithme
ALGORITHMES = {
    kmeans.NOM: kmeans,
    kmedoids.NOM: kmedoids,
    dbscan.NOM: dbscan,
    agnes.NOM: agnes,
    diana.NOM: diana,
}
TAILLE_ECHANTILLON = 3000
COULEURS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD']


# ---------------------------------------------------------------------------
# Préparation
# ---------------------------------------------------------------------------
def normaliser_tout(X, methode):
    # ici pas de train/test : on normalise avec les statistiques de toutes les lignes
    if methode == 'Z-score':
        ecarts = X.std(axis=0)
        ecarts[ecarts == 0] = 1
        return (X - X.mean(axis=0)) / ecarts
    if methode == 'Min-Max':
        etendue = X.max(axis=0) - X.min(axis=0)
        etendue[etendue == 0] = 1
        return (X - X.min(axis=0)) / etendue
    return X.copy()


def courbe_k(algo, p, Xs, D, k_max):
    # pour k = 1 ... k_max : la mesure du coude (inertie, coût) donnée par l'algorithme + la silhouette
    lignes = []
    for essai in ALGORITHMES[algo].courbe(p, Xs, D, k_max):
        labels = essai.pop('labels')
        essai['silhouette'] = np.nanmean(cc.silhouette_par_point(D, labels)) if essai['k'] >= 2 else np.nan
        lignes.append(essai)
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
def parametres(algo, Xs, D):
    module = ALGORITHMES[algo]
    p = module.parametres(Xs, D)   # paramètres propres à l'algorithme (liaison d'AGNES, eps de DBSCAN...)
    if not module.UTILISE_K:
        return p

    # choix de k : commun à K-Means, K-Medoids, AGNES et DIANA
    if 'clu_k' not in st.session_state:
        st.session_state.clu_k = 3
    c1, c2 = st.columns([1, 2])
    k_max = c1.number_input("k maximum à tester", 3, 15, 10)
    if c2.button("📈 Chercher le meilleur k (coude + silhouette)"):
        with st.spinner("Calcul pour chaque k..."):
            courbe = courbe_k(algo, p, Xs, D, int(k_max))
        colonne = module.COLONNE_COUDE
        if colonne is not None:
            suggestion = int(courbe['k'][cc.point_du_coude(courbe['k'], courbe[colonne])])
        else:
            suggestion = int(courbe.loc[courbe['silhouette'].idxmax(), 'k'])
        st.session_state.courbe_clu = {'algo': algo, 'courbe': courbe, 'suggestion': suggestion}
        st.session_state.clu_k = max(2, suggestion)

    p['k'] = st.slider("Nombre de clusters k", 2, 15, key='clu_k')

    info = st.session_state.get('courbe_clu')
    if info is not None and info['algo'] == algo:
        afficher_courbe_k(info, algo)
    return p


def afficher_courbe_k(info, algo):
    courbe = info['courbe']
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    colonne = ALGORITHMES[algo].COLONNE_COUDE
    if colonne is not None:
        axes[0].plot(courbe['k'], courbe[colonne], marker='o')
        axes[0].axvline(info['suggestion'], color='red', linestyle='--', label=f"coude : k = {info['suggestion']}")
        axes[0].set_ylabel(colonne)
        axes[0].set_title("Méthode du coude (Elbow)")
        axes[0].legend()
    else:
        axes[0].axis('off')
        axes[0].text(0.5, 0.5, f"Pour {algo} on choisit k\navec la silhouette (à droite)",
                     ha='center', va='center')
    axes[1].plot(courbe['k'], courbe['silhouette'], marker='s', color='#55A868')
    meilleur = int(courbe.loc[courbe['silhouette'].idxmax(), 'k'])
    axes[1].axvline(meilleur, color='red', linestyle='--', label=f"meilleure silhouette : k = {meilleur}")
    axes[1].set_ylabel('silhouette moyenne')
    axes[1].set_title("Silhouette selon k")
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel('k')
        ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Le curseur k a été mis à **{max(2, info['suggestion'])}**. Le coude = l'endroit où ajouter un cluster "
               "ne réduit presque plus l'inertie. La silhouette mesure si les points sont bien dans leur cluster.")


# ---------------------------------------------------------------------------
# Résultats
# ---------------------------------------------------------------------------
def interpreter_silhouette(s):
    if np.isnan(s):
        return "non calculable (il faut au moins 2 clusters)"
    if s > 0.7:
        return "structure **forte** : clusters bien séparés"
    if s > 0.5:
        return "structure **raisonnable**"
    if s > 0.25:
        return "structure **faible** : les clusters se chevauchent"
    return "**pas de vraie structure** de clusters"


def afficher_resultats(res, df, features):
    labels = res['labels']
    lignes = res['lignes']
    algo = res['algo']
    st.header(f"Résultats : {algo}")
    st.caption(f"{res['description']} | {len(lignes)} lignes utilisées | normalisation : {res['normalisation']}")

    clusters = [c for c in np.unique(labels) if c != -1]
    nb_bruit = int((labels == -1).sum())
    s_moy = res['silhouette']
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nombre de clusters", len(clusters))
    c2.metric("Silhouette moyenne", f"{s_moy:.4f}" if not np.isnan(s_moy) else "-")
    if 'inertie' in res['infos']:
        c3.metric("Inertie", f"{res['infos']['inertie']:.2f}")
    elif 'cout' in res['infos']:
        c3.metric("Coût (somme des distances)", f"{res['infos']['cout']:.2f}")
    if algo == 'DBSCAN':
        c4.metric("Points de bruit", f"{nb_bruit} ({nb_bruit / len(labels) * 100:.1f}%)")
    elif res.get('purete') is not None:
        c4.metric("Pureté (vs classes)", f"{res['purete']:.4f}")
    st.write(f"Silhouette : {interpreter_silhouette(s_moy)}.")
    tailles = pd.Series(labels[labels != -1]).value_counts()
    if len(tailles) >= 2 and tailles.iloc[0] / tailles.sum() > 0.9:
        petits = tailles.iloc[1:]
        st.warning(f"⚠️ Un cluster contient **{tailles.iloc[0] / tailles.sum() * 100:.1f}%** des points et les autres sont "
                   f"minuscules ({', '.join(str(t) for t in petits.values[:5])} points). Les petits clusters sont "
                   "probablement des **valeurs aberrantes** isolées : la silhouette peut alors être élevée sans que les "
                   "groupes aient un sens. Traitez les valeurs invalides / aberrantes dans le Prétraitement.")

    # données d'origine + colonne cluster (pour le téléchargement CSV en bas de page)
    donnees = df.iloc[lignes][features].reset_index(drop=True)
    donnees['cluster'] = np.where(labels == -1, 'bruit', labels.astype(str))
    # silhouette moyenne de chaque cluster (graphique « Silhouette par cluster »)
    labels_sil = pd.Series(res['labels_silhouette'])
    sil_par_cluster = pd.Series(res['silhouette_points']).groupby(
        np.where(labels_sil == -1, 'bruit', labels_sil.astype(str))).mean()

    # --- projection ACP
    c1, c2 = st.columns(2)
    with c1:
        X_lignes = res['X'][lignes]
        affiches = cc.echantillon(len(lignes), TAILLE_ECHANTILLON)
        projection, variance, moyenne, vecteurs = cc.acp_2d(X_lignes)
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for i in range(len(clusters)):
            masque = labels[affiches] == clusters[i]
            ax.scatter(projection[affiches][masque, 0], projection[affiches][masque, 1], s=12, alpha=0.6,
                       color=COULEURS[i % 10], label=f"cluster {clusters[i]}")
        if nb_bruit > 0:
            masque = labels[affiches] == -1
            ax.scatter(projection[affiches][masque, 0], projection[affiches][masque, 1], s=10, color='black',
                       marker='x', alpha=0.5, label='bruit')
        if 'centres' in res['infos']:
            centres = (res['infos']['centres'] - moyenne) @ vecteurs
            if centres.shape[1] == 1:
                centres = np.column_stack([centres, np.zeros(len(centres))])
            ax.scatter(centres[:, 0], centres[:, 1], s=250, color='red', marker='*', edgecolor='black',
                       label='centres' if algo == 'K-Means' else 'médoïdes')
        ax.set_xlabel(f"axe 1 ({variance[0] * 100:.1f}% de la variance)")
        ax.set_ylabel(f"axe 2 ({variance[1] * 100:.1f}% de la variance)" if len(variance) > 1 else "axe 2")
        ax.set_title("Projection en 2D (ACP)")
        ax.legend(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"L'ACP résume les {len(features)} variables en 2 axes qui gardent "
                   f"{sum(variance) * 100:.1f}% de l'information (variance).")
    with c2:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        valeurs = sil_par_cluster.drop(index='bruit', errors='ignore')
        ax.bar(valeurs.index, valeurs.values, color=[COULEURS[i % 10] for i in range(len(valeurs))])
        ax.axhline(s_moy, color='red', linestyle='--', label=f'moyenne = {s_moy:.3f}')
        ax.set_xlabel('cluster')
        ax.set_ylabel('silhouette moyenne')
        ax.set_title('Silhouette par cluster')
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Silhouette d'un point : (b − a) / max(a, b), avec a = distance moyenne à son cluster et "
                   "b = distance moyenne au cluster voisin. Proche de 1 : bien placé ; négatif : mal placé.")

    # --- spécifique à chaque algorithme (dendrogramme d'AGNES, divisions de DIANA...)
    ALGORITHMES[algo].afficher(res)
    if 'iterations' in res['infos']:
        st.caption(f"Convergence en {res['infos']['iterations']} itérations (meilleur essai).")

    # --- comparaison avec les vraies classes
    if res.get('tableau_classes') is not None:
        st.subheader(f"Comparaison avec les vraies classes ({res['classe']})")
        st.dataframe(res['tableau_classes'])
        st.markdown(f"**Pureté = {res['purete']:.4f}** : pour chaque cluster on prend la classe majoritaire ; la pureté "
                    "est la part des points qui sont dans la classe majoritaire de leur cluster.")
        st.caption("Le clustering n'a jamais vu les classes (non supervisé). Cette comparaison montre seulement si les "
                   "groupes trouvés « naturellement » correspondent aux vraies classes.")

    st.download_button("⬇️ Télécharger les données avec la colonne cluster (CSV)",
                       donnees.to_csv(index=False).encode('utf-8'), file_name=f"clustering_{algo}.csv", mime='text/csv')


def enregistrer_resultat(res):
    ligne = {'Tâche': 'Clustering', 'Modèle': res['algo'], 'Paramètres': res['description'],
             'Cible': res['classe'] if res['classe'] else '-',
             'Silhouette': res['silhouette'], 'Nb clusters': len([c for c in np.unique(res['labels']) if c != -1]),
             'Pureté': res['purete'], 'Lignes': len(res['lignes'])}
    st.session_state.resultats = [r for r in st.session_state.resultats
                                  if not (r['Modèle'] == ligne['Modèle'] and r['Paramètres'] == ligne['Paramètres']
                                          and r['Tâche'] == 'Clustering')]
    st.session_state.resultats.append(ligne)


# ---------------------------------------------------------------------------
def render():
    st.header("🔵 Clustering")
    if not a_des_donnees():
        st.info("Chargez d'abord un jeu de données dans la page **Chargement**.")
        return
    df = st.session_state.df.reset_index(drop=True)

    st.info("ℹ️ Le clustering est **non supervisé** : il n'y a pas de cible à prédire, donc **pas de séparation "
            "train/test**. Toutes les lignes sont utilisées et la qualité se mesure avec la silhouette.")

    # --- 1. données
    st.subheader("1. Données")
    candidates_classe = [c for c in nt.colonnes_donnees(df) if 1 < df[c].nunique() <= 20]
    defaut = st.session_state.get('cible_separation')
    if defaut not in candidates_classe:
        texte = [c for c in candidates_classe if c in nt.colonnes_texte(df)]
        defaut = texte[-1] if len(texte) > 0 else '(aucune)'
    options = ['(aucune)'] + candidates_classe
    classe = st.selectbox("Colonne de classe pour comparer les clusters (optionnelle, jamais utilisée pour le clustering)",
                          options, index=options.index(defaut))
    classe = None if classe == '(aucune)' else classe

    numeriques = [c for c in nt.colonnes_numeriques(df) if c != classe]
    if len(numeriques) == 0:
        st.error("Aucune variable numérique. Convertissez ou encodez les colonnes dans le Prétraitement.")
        return
    features = st.multiselect("Variables utilisées pour le clustering", numeriques, default=numeriques)
    if len(features) == 0:
        st.info("Choisissez au moins une variable.")
        return
    manquantes = [c for c in features if df[c].isnull().any()]
    if len(manquantes) > 0:
        st.error(f"Valeurs manquantes dans : {', '.join(manquantes)}. Traitez-les dans **Prétraitement → Valeurs manquantes**.")
        return

    normalisation = st.radio("Normalisation", ['Z-score', 'Min-Max', 'aucune'], horizontal=True,
                             help="Indispensable : K-Means, DBSCAN... calculent des distances, une variable avec de "
                                  "grandes valeurs dominerait toutes les autres.")
    X = normaliser_tout(df[features].values.astype(float), normalisation)
    idx = cc.echantillon(len(X), TAILLE_ECHANTILLON)
    if len(idx) < len(X):
        st.caption(f"ℹ️ {len(X)} lignes : K-Medoids, DBSCAN, AGNES, DIANA et la silhouette utilisent un échantillon "
                   f"aléatoire de {TAILLE_ECHANTILLON} lignes (la matrice de toutes les distances serait trop grande). "
                   "K-Means utilise toutes les lignes.")
    D = cc.matrice_distances(X[idx])

    # --- 2. algorithme
    st.subheader("2. Algorithme")
    algo = st.radio("Algorithme", list(ALGORITHMES), horizontal=True)
    st.markdown(ALGORITHMES[algo].PRINCIPE)
    p = parametres(algo, X[idx], D)

    if st.button("🚀 Lancer le clustering", type='primary'):
        with st.spinner("Clustering en cours..."):
            labels, lignes, infos = ALGORITHMES[algo].lancer(p, X, D, idx)
            # silhouette calculée sur l'échantillon
            if len(lignes) == len(X) and len(idx) < len(X):   # K-Means : toutes les lignes
                labels_sil = labels[idx]
            else:
                labels_sil = labels
            sil_points = cc.silhouette_par_point(D, labels_sil)
            s_moy = np.nanmean(sil_points) if not np.all(np.isnan(sil_points)) else np.nan

        description = ALGORITHMES[algo].description(p)

        res = {'algo': algo, 'description': description, 'labels': np.array(labels), 'lignes': lignes,
               'infos': infos, 'X': X, 'silhouette': s_moy, 'silhouette_points': sil_points,
               'labels_silhouette': np.array(labels_sil), 'lignes_silhouette': idx,
               'normalisation': normalisation, 'classe': classe, 'purete': None, 'tableau_classes': None}
        if classe is not None:
            vraies = df[classe].astype(str).values[lignes]
            res['purete'], res['tableau_classes'] = cc.purete(np.array(labels), vraies)
        enregistrer_resultat(res)
        res['signature'] = (st.session_state.nom_donnees, len(st.session_state.etapes), tuple(features), normalisation)
        st.session_state.res_clustering = res

    res = st.session_state.get('res_clustering')
    signature = (st.session_state.nom_donnees, len(st.session_state.etapes), tuple(features), normalisation)
    if res is not None and res.get('signature') == signature and res.get('algo') in ALGORITHMES:
        st.divider()
        afficher_resultats(res, df, features)
        st.caption("✅ Résultat enregistré pour la page **Comparaison**.")
