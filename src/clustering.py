# Page 6 : clustering (K-Means, K-Medoids, DBSCAN, AGNES, DIANA)
# Apprentissage NON supervisé : pas de cible, pas de séparation train/test.
# K-Means, K-Medoids, DIANA, la silhouette et l'ACP sont programmés à la main (clustering_calculs.py).

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.cluster import DBSCAN
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

from src import nettoyage as nt
from src import clustering_calculs as cc
from src.etat import a_des_donnees

MODELES = ['K-Means', 'K-Medoids', 'DBSCAN', 'AGNES', 'DIANA']
TAILLE_ECHANTILLON = 3000
COULEURS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD']

PRINCIPES = {
    'K-Means': "On choisit **k** centres au hasard, chaque point va vers le centre le plus proche, puis chaque centre "
               "devient la **moyenne** de ses points. On répète jusqu'à ce que les centres ne bougent plus. "
               "Objectif : minimiser l'**inertie** (somme des distances au carré au centre).",
    'K-Medoids': "Comme K-Means, mais le centre est un **vrai point** du dataset (le médoïde) : celui qui a la plus petite "
                 "somme des distances aux autres points de son cluster. Plus robuste aux valeurs aberrantes.",
    'DBSCAN': "Clustering par **densité** : un point est « central » s'il a au moins **min_points** voisins à une distance "
              "≤ **eps**. Les zones denses forment les clusters, les points isolés sont du **bruit**. "
              "Pas besoin de donner k, et les clusters peuvent avoir n'importe quelle forme.",
    'AGNES': "Hiérarchique **ascendant** : au départ chaque point est un cluster, puis on fusionne à chaque étape les "
             "deux clusters les plus proches, jusqu'à n'en avoir plus qu'un. On coupe ensuite le **dendrogramme** "
             "pour obtenir k clusters.",
    'DIANA': "Hiérarchique **descendant** : au départ un seul cluster contient tout. À chaque étape on divise le "
             "cluster de plus grand **diamètre** : son point le plus isolé forme un nouveau groupe et on y déplace les "
             "points plus proches de ce groupe que du reste.",
}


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


def lancer(algo, p, X, D, idx):
    # renvoie les labels pour les lignes utilisées + infos utiles à l'affichage
    infos = {}
    if algo == 'K-Means':
        res = cc.kmeans(X, p['k'])
        infos = {'inertie': res['inertie'], 'iterations': res['iterations'], 'centres': res['centres']}
        return res['labels'], np.arange(len(X)), infos

    Xs = X[idx]
    if algo == 'K-Medoids':
        res = cc.kmedoids(D, p['k'])
        infos = {'cout': res['cout'], 'iterations': res['iterations'], 'centres': Xs[res['medoides']]}
        labels = res['labels']
    elif algo == 'DBSCAN':
        labels = DBSCAN(eps=p['eps'], min_samples=p['min_points']).fit(Xs).labels_
    elif algo == 'AGNES':
        Z = linkage(Xs, method=p['lien'])
        labels = fcluster(Z, p['k'], criterion='maxclust') - 1
        infos = {'Z': Z}
    else:
        res = cc.diana(D, p['k'])
        labels = res['labels']
        infos = {'historique': res['historique']}
    return labels, idx, infos


def courbe_k(algo, p, Xs, D, k_max):
    # pour k = 1 ... k_max : inertie (K-Means), coût (K-Medoids) et silhouette
    lignes = []
    Z = linkage(Xs, method=p['lien']) if algo == 'AGNES' else None
    for k in range(1, k_max + 1):
        ligne = {'k': k}
        if algo == 'K-Means':
            res = cc.kmeans(Xs, k)
            labels = res['labels']
            ligne['inertie'] = res['inertie']
        elif algo == 'K-Medoids':
            res = cc.kmedoids(D, k)
            labels = res['labels']
            ligne['coût'] = res['cout']
        elif algo == 'AGNES':
            labels = fcluster(Z, k, criterion='maxclust') - 1
        else:
            labels = cc.diana(D, k)['labels']
        ligne['silhouette'] = np.nanmean(cc.silhouette_par_point(D, labels)) if k >= 2 else np.nan
        lignes.append(ligne)
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
def parametres(algo, Xs, D):
    p = {}
    if 'clu_k' not in st.session_state:
        st.session_state.clu_k = 3

    if algo == 'AGNES':
        p['lien'] = st.selectbox("Critère de liaison (distance entre deux clusters)", ['ward', 'average', 'complete', 'single'],
                                 help="ward : fusion qui augmente le moins l'inertie | average : distance moyenne | "
                                      "complete : distance maximale | single : distance minimale")

    if algo in ['K-Means', 'K-Medoids', 'AGNES', 'DIANA']:
        c1, c2 = st.columns([1, 2])
        k_max = c1.number_input("k maximum à tester", 3, 15, 10)
        if c2.button("📈 Chercher le meilleur k (coude + silhouette)"):
            with st.spinner("Calcul pour chaque k..."):
                courbe = courbe_k(algo, p, Xs, D, int(k_max))
            if algo in ['K-Means', 'K-Medoids']:
                colonne = 'inertie' if algo == 'K-Means' else 'coût'
                suggestion = int(courbe['k'][cc.point_du_coude(courbe['k'], courbe[colonne])])
            else:
                suggestion = int(courbe.loc[courbe['silhouette'].idxmax(), 'k'])
            st.session_state.courbe_clu = {'algo': algo, 'courbe': courbe, 'suggestion': suggestion}
            st.session_state.clu_k = max(2, suggestion)

        p['k'] = st.slider("Nombre de clusters k", 2, 15, key='clu_k')

        info = st.session_state.get('courbe_clu')
        if info is not None and info['algo'] == algo:
            afficher_courbe_k(info, algo)

    if algo == 'DBSCAN':
        if 'clu_eps' not in st.session_state:
            st.session_state.clu_eps = 0.5
        c1, c2 = st.columns(2)
        p['min_points'] = c1.slider("min_points (voisins minimum pour être un point central)", 2, 50,
                                    min(50, max(4, 2 * Xs.shape[1])),
                                    help="Règle souvent utilisée : 2 × nombre de variables.")
        if c2.button("📈 Graphe k-distance (pour choisir eps)"):
            kd = cc.k_distances(D, p['min_points'])
            position = cc.point_du_coude(np.arange(len(kd)), kd)
            st.session_state.kdist = {'kd': kd, 'eps': float(kd[position]), 'min_points': p['min_points']}
            st.session_state.clu_eps = round(float(kd[position]), 3)
        p['eps'] = st.number_input("eps (rayon du voisinage)", min_value=0.001, step=0.05, format="%.3f", key='clu_eps')

        info = st.session_state.get('kdist')
        if info is not None:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.plot(info['kd'])
            ax.axhline(info['eps'], color='red', linestyle='--', label=f"eps suggéré = {info['eps']:.3f}")
            ax.set_xlabel('points triés')
            ax.set_ylabel(f"distance au {info['min_points'] - 1}e voisin")
            ax.set_title("Graphe k-distance : le coude donne eps")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Avant le coude : points dans des zones denses. Après : points isolés (bruit). "
                       "eps = distance au niveau du coude.")
    return p


def afficher_courbe_k(info, algo):
    courbe = info['courbe']
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    if algo in ['K-Means', 'K-Medoids']:
        colonne = 'inertie' if algo == 'K-Means' else 'coût'
        axes[0].plot(courbe['k'], courbe[colonne], marker='o')
        axes[0].axvline(info['suggestion'], color='red', linestyle='--', label=f"coude : k = {info['suggestion']}")
        axes[0].set_ylabel(colonne)
        axes[0].set_title("Méthode du coude (Elbow)")
        axes[0].legend()
    else:
        axes[0].axis('off')
        axes[0].text(0.5, 0.5, "Pour AGNES et DIANA on choisit k\navec la silhouette (à droite)\net le dendrogramme",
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
    if algo == 'DBSCAN' and len(clusters) <= 1:
        st.warning("DBSCAN n'a trouvé qu'un seul cluster (ou aucun) : eps est trop grand ou trop petit. "
                   "Utilisez le graphe k-distance pour choisir eps.")

    # --- profil des clusters (valeurs d'origine, pas normalisées)
    st.subheader("Profil des clusters")
    donnees = df.iloc[lignes][features].reset_index(drop=True)
    donnees['cluster'] = np.where(labels == -1, 'bruit', labels.astype(str))
    sil = pd.Series(res['silhouette_points'], index=res['lignes_silhouette'])
    resume = donnees.groupby('cluster')[features].mean()
    resume.insert(0, 'taille', donnees['cluster'].value_counts())
    resume.insert(1, '%', (resume['taille'] / len(donnees) * 100).round(1))
    labels_sil = pd.Series(res['labels_silhouette'])
    sil_par_cluster = pd.Series(res['silhouette_points']).groupby(
        np.where(labels_sil == -1, 'bruit', labels_sil.astype(str))).mean()
    resume.insert(2, 'silhouette', sil_par_cluster.reindex(resume.index).round(3))
    st.dataframe(resume.round(3))
    st.caption("Moyenne de chaque variable dans chaque cluster (valeurs d'origine) : c'est ce qui permet de "
               "**décrire** chaque groupe (ex : « cluster 0 = clients jeunes avec de petites commandes »).")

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

    # --- spécifique à chaque algorithme
    if algo == 'AGNES':
        st.subheader("Dendrogramme")
        Z = res['infos']['Z']
        k = len(clusters)
        coupe = (Z[-k, 2] + Z[-(k - 1), 2]) / 2 if k >= 2 else Z[-1, 2]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        dendrogram(Z, truncate_mode='lastp', p=30, ax=ax, color_threshold=coupe, leaf_font_size=8)
        ax.axhline(coupe, color='red', linestyle='--', label=f'coupe → {k} clusters')
        ax.set_ylabel('distance de fusion')
        ax.set_title("Dendrogramme AGNES (30 dernières fusions)")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Chaque fusion est dessinée à la hauteur de la distance entre les deux clusters fusionnés. "
                   "Couper au-dessus d'un grand saut vertical donne des clusters bien séparés.")
    if algo == 'DIANA':
        st.subheader("Divisions successives")
        st.dataframe(res['infos']['historique'], hide_index=True)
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
    algo = st.radio("Algorithme", MODELES, horizontal=True)
    st.markdown(PRINCIPES[algo])
    p = parametres(algo, X[idx], D)

    if st.button("🚀 Lancer le clustering", type='primary'):
        with st.spinner("Clustering en cours..."):
            labels, lignes, infos = lancer(algo, p, X, D, idx)
            # silhouette calculée sur l'échantillon
            if algo == 'K-Means':
                labels_sil = labels[idx]
            else:
                labels_sil = labels
            sil_points = cc.silhouette_par_point(D, labels_sil)
            s_moy = np.nanmean(sil_points) if not np.all(np.isnan(sil_points)) else np.nan

        if algo == 'DBSCAN':
            description = f"eps = {p['eps']}, min_points = {p['min_points']}"
        elif algo == 'AGNES':
            description = f"k = {p['k']}, liaison {p['lien']}"
        else:
            description = f"k = {p['k']}"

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
    if res is not None and res.get('signature') == signature:
        st.divider()
        afficher_resultats(res, df, features)
        st.caption("✅ Résultat enregistré pour la page **Comparaison**.")
