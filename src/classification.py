# Page 4 : classification (KNN, Naïve Bayes, C4.5, CART, réseau de neurones MLP)
# On utilise sklearn seulement pour les modèles. La séparation, la normalisation et les mesures
# sont programmées à la main dans mesures.py (reprises des TPs).

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning

from src import nettoyage as nt
from src.mesures import (SEED, separer_indices, normaliser_zscore, normaliser_minmax, matrice_confusion,
                         mesures_par_classe, calculer_mesures, tableau_racine, regles_arbre)
from src.etat import a_des_donnees

MODELES = ['KNN (k plus proches voisins)', 'Naïve Bayes', 'Arbre de décision (C4.5 / CART)', 'Réseau de neurones (MLP)']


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
        'df_test': df.iloc[test_idx], 'source': source, 'nb_sans_cible': nb_sans_cible,
    }


def classe_positive_par_defaut(classes, y):
    if sorted(classes) == ['0', '1']:
        return '1'
    # sinon la classe la plus rare (c'est souvent celle qu'on veut détecter : malade, fraude...)
    compte = pd.Series(y).value_counts()
    return compte.index[-1]


# ---------------------------------------------------------------------------
# Paramètres de chaque modèle
# ---------------------------------------------------------------------------
def chercher_meilleur_k(X_train, y_train, normaliser, distance, classes, positive):
    # on choisit k sur une partie "validation" du train, jamais sur le test (sinon c'est de la triche)
    tr, val = separer_indices(len(y_train), 0.2, SEED, y_train)
    Xa, Xv = X_train[tr], X_train[val]
    if normaliser:
        Xa, Xv = normaliser_zscore(Xa, Xv)

    lignes = []
    for k in range(1, min(31, len(tr)), 2):   # k impair pour éviter les égalités de vote
        modele = KNeighborsClassifier(n_neighbors=k, metric=distance)
        modele.fit(Xa, y_train[tr])
        pred = modele.predict(Xv)
        res = calculer_mesures(y_train[val], pred, classes, positive)
        res['k'] = k
        lignes.append(res)
    courbe = pd.DataFrame(lignes)
    # meilleur k selon le F1-score (et pas la précision comme dans le TP1)
    meilleur_k = int(courbe.loc[courbe['F1-score'].idxmax(), 'k'])
    return courbe, meilleur_k


def parametres_knn(donnees, classes, positive):
    st.markdown("**Principe :** pour classer un exemple, on cherche les **k** exemples du train les plus proches "
                "(distance) et on prend la classe majoritaire parmi eux.")
    if 'knn_k' not in st.session_state:
        st.session_state.knn_k = 5

    c1, c2 = st.columns(2)
    distance = c1.selectbox("Distance", ['euclidean', 'manhattan'],
                            format_func=lambda d: 'euclidienne' if d == 'euclidean' else 'manhattan')
    normaliser = c2.checkbox("Normaliser (Z-score, statistiques du train)", value=True,
                             help="Indispensable pour KNN : sinon les variables avec de grandes valeurs dominent la distance.")

    if st.button("🔍 Chercher le meilleur k (sur une validation prise dans le train)"):
        with st.spinner("Test de k = 1, 3, 5, ... 29"):
            courbe, meilleur = chercher_meilleur_k(donnees['X_train'], donnees['y_train'], normaliser,
                                                   distance, classes, positive)
        st.session_state.courbe_k = courbe
        st.session_state.knn_k = meilleur

    k = st.slider("Nombre de voisins k", 1, 50, key='knn_k')

    if st.session_state.get('courbe_k') is not None:
        courbe = st.session_state.courbe_k
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(courbe['k'], courbe['Precision'], marker='o', label='Précision')
        ax.plot(courbe['k'], courbe['Recall'], marker='s', label='Rappel')
        ax.plot(courbe['k'], courbe['F1-score'], marker='^', label='F-mesure')
        ax.set_xlabel('k')
        ax.set_ylabel('score (validation)')
        ax.set_title('Choix de k sur la validation')
        ax.set_xticks(list(courbe['k']))
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
        plt.close(fig)
        meilleur = int(courbe.loc[courbe['F1-score'].idxmax(), 'k'])
        st.caption(f"Meilleur k selon le F1-score de validation : **{meilleur}** (le curseur a été mis à cette valeur).")

    return {'k': k, 'distance': distance, 'normaliser': normaliser}


def parametres_bayes():
    st.markdown("**Principe :** on calcule pour chaque classe $P(classe) \\times \\prod P(x_i | classe)$ en supposant "
                "les variables **indépendantes** entre elles (hypothèse « naïve »), et on choisit la classe la plus probable.")
    version = st.radio("Version", ['Gaussienne', 'Multinomiale'], horizontal=True)
    if version == 'Gaussienne':
        st.caption("Suppose que chaque variable suit une loi normale dans chaque classe. Adaptée aux variables continues. "
                   "Pas besoin de normalisation.")
    else:
        st.caption("Faite pour des comptages (nombre de mots dans un texte). N'accepte pas les valeurs négatives : "
                   "les données sont ramenées entre 0 et 1 (Min-Max, statistiques du train), comme dans le TP2.")
    return {'version': version, 'normaliser': False}


def parametres_arbre():
    st.markdown("**Principe :** l'arbre pose des questions du type « attribut ≤ seuil ? » et choisit à chaque nœud "
                "la division qui sépare le mieux les classes.")
    critere = st.radio("Algorithme", ['C4.5 (entropie)', 'CART (Gini)'], horizontal=True)
    if critere.startswith('C4.5'):
        st.caption("C4.5 utilise le **gain ratio**. sklearn n'implémente pas exactement le gain ratio : le critère "
                   "`entropy` est le plus proche (comme dans le TP3). Le gain ratio calculé à la main est affiché dans les résultats.")
    else:
        st.caption("CART construit un arbre **binaire** avec l'**indice de Gini** : $Gini = 1 - \\sum p_i^2$. "
                   "`DecisionTreeClassifier` de sklearn est une implémentation de CART.")

    c1, c2 = st.columns(2)
    profondeur = c1.slider("Profondeur maximale (0 = illimitée)", 0, 20, 0)
    elagage = c2.radio("Élagage (ccp_alpha)", ['automatique (validation)', 'aucun', 'manuel'],
                       help="Plus alpha est grand, plus on coupe de branches : l'arbre est plus simple et généralise mieux.")
    alpha = 0.0
    if elagage == 'manuel':
        alpha = st.number_input("ccp_alpha", min_value=0.0, max_value=0.5, value=0.01, step=0.005, format="%.4f")
    st.caption("Pas besoin de normalisation : un arbre compare une seule variable à la fois avec un seuil.")
    return {'critere': 'entropy' if critere.startswith('C4.5') else 'gini', 'nom': critere.split(' ')[0],
            'profondeur': None if profondeur == 0 else profondeur, 'elagage': elagage, 'alpha': alpha,
            'normaliser': False}


def parametres_mlp():
    st.markdown("**Principe :** des neurones organisés en couches. Chaque neurone calcule une somme pondérée de ses "
                "entrées puis applique une fonction d'activation. Les poids sont ajustés par rétropropagation de l'erreur.")
    c1, c2 = st.columns(2)
    texte_couches = c1.text_input("Couches cachées (neurones par couche, séparés par des virgules)", value="16, 8")
    activation = c2.selectbox("Fonction d'activation", ['relu', 'tanh', 'logistic', 'identity'])
    c1, c2, c3 = st.columns(3)
    lr = c1.selectbox("Taux d'apprentissage", [0.0001, 0.001, 0.01, 0.1], index=1)
    max_iter = c2.number_input("Itérations maximum", 50, 3000, 500, step=50)
    normaliser = c3.checkbox("Normaliser (Z-score, statistiques du train)", value=True,
                             help="Fortement conseillé pour un réseau de neurones (voir TP5).")
    try:
        couches = tuple(int(n) for n in texte_couches.replace(' ', '').split(',') if n != '')
    except ValueError:
        st.error("Écrivez les couches sous la forme : 16, 8")
        couches = (16, 8)
    st.caption(f"Architecture : entrée → {' → '.join(str(c) for c in couches)} → sortie (gérée automatiquement)")
    return {'couches': couches, 'activation': activation, 'lr': lr, 'max_iter': int(max_iter), 'normaliser': normaliser}


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
def choisir_alpha(X_train, y_train, critere, profondeur, classes, positive):
    # même idée que le TP3, mais on choisit alpha sur une validation (et pas sur le test)
    tr, val = separer_indices(len(y_train), 0.2, SEED, y_train)
    arbre = DecisionTreeClassifier(criterion=critere, max_depth=profondeur, random_state=SEED)
    chemin = arbre.cost_complexity_pruning_path(X_train[tr], y_train[tr])
    alphas = np.unique(chemin.ccp_alphas)
    if len(alphas) > 30:   # trop de valeurs : on en garde 30 réparties
        alphas = alphas[np.linspace(0, len(alphas) - 1, 30).astype(int)]

    lignes = []
    for a in alphas:
        arbre = DecisionTreeClassifier(criterion=critere, max_depth=profondeur, ccp_alpha=a, random_state=SEED)
        arbre.fit(X_train[tr], y_train[tr])
        res = calculer_mesures(y_train[val], arbre.predict(X_train[val]), classes, positive)
        lignes.append({'alpha': a, 'feuilles': arbre.get_n_leaves(), 'F1 validation': res['F1-score'],
                       'accuracy validation': res['Accuracy']})
    courbe = pd.DataFrame(lignes)
    # meilleur F1 ; en cas d'égalité on prend le plus grand alpha (l'arbre le plus simple)
    meilleur_f1 = courbe['F1 validation'].max()
    meilleur_alpha = courbe[courbe['F1 validation'] >= meilleur_f1 - 1e-9]['alpha'].max()
    return meilleur_alpha, courbe


def entrainer(nom_modele, p, donnees, features, classes, positive):
    X_train, X_test = donnees['X_train'], donnees['X_test']
    y_train, y_test = donnees['y_train'], donnees['y_test']
    extras = {}

    if p.get('normaliser'):
        X_train, X_test = normaliser_zscore(X_train, X_test)

    if nom_modele.startswith('KNN'):
        modele = KNeighborsClassifier(n_neighbors=p['k'], metric=p['distance'])
        nom_court = 'KNN'
        description = f"k = {p['k']}, distance {p['distance']}, normalisation : {'oui' if p['normaliser'] else 'non'}"

    elif nom_modele.startswith('Naïve'):
        if p['version'] == 'Gaussienne':
            modele = GaussianNB()
            nom_court = 'Naïve Bayes gaussien'
        else:
            X_train, X_test = normaliser_minmax(X_train, X_test)
            modele = MultinomialNB()
            nom_court = 'Naïve Bayes multinomial'
        description = p['version']

    elif nom_modele.startswith('Arbre'):
        alpha = p['alpha']
        if p['elagage'] == 'automatique (validation)':
            alpha, courbe = choisir_alpha(X_train, y_train, p['critere'], p['profondeur'], classes, positive)
            extras['courbe_alpha'] = courbe
        elif p['elagage'] == 'aucun':
            alpha = 0.0
        modele = DecisionTreeClassifier(criterion=p['critere'], max_depth=p['profondeur'], ccp_alpha=alpha,
                                        random_state=SEED)
        extras['tableau_racine'] = tableau_racine(X_train, y_train, features)
        extras['alpha'] = alpha
        nom_court = p['nom']
        description = (f"profondeur max {p['profondeur'] if p['profondeur'] else 'illimitée'}, "
                       f"élagage {p['elagage']} (alpha = {alpha:.4f})")

    else:
        modele = MLPClassifier(hidden_layer_sizes=p['couches'], activation=p['activation'],
                               learning_rate_init=p['lr'], max_iter=p['max_iter'], random_state=SEED)
        nom_court = 'MLP'
        description = (f"couches {p['couches']}, {p['activation']}, lr = {p['lr']}, max_iter = {p['max_iter']}, "
                       f"normalisation : {'oui' if p['normaliser'] else 'non'}")

    # entraînement (on récupère l'avertissement de non-convergence du MLP au lieu de l'afficher dans la console)
    with warnings.catch_warnings(record=True) as avertissements:
        warnings.simplefilter('always', ConvergenceWarning)
        modele.fit(X_train, y_train)
    if nom_court == 'MLP':
        extras['converge'] = not any(issubclass(a.category, ConvergenceWarning) for a in avertissements)
        extras['loss'] = modele.loss_curve_
        extras['n_iter'] = modele.n_iter_

    y_pred = modele.predict(X_test)
    y_pred_train = modele.predict(X_train)
    probas = modele.predict_proba(X_test) if hasattr(modele, 'predict_proba') else None

    return {
        'nom_court': nom_court, 'description': description, 'modele': modele, 'extras': extras,
        'y_test': y_test, 'y_pred': y_pred, 'probas': probas, 'classes': classes, 'positive': positive,
        'mesures_test': calculer_mesures(y_test, y_pred, classes, positive),
        'mesures_train': calculer_mesures(y_train, y_pred_train, classes, positive),
        'features': features, 'df_test': donnees['df_test'], 'source': donnees['source'],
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
# Affichage des résultats
# ---------------------------------------------------------------------------
def afficher_matrice(mat, classes, titre):
    taille = max(4, len(classes) * 1.2)
    fig, ax = plt.subplots(figsize=(taille + 1, taille))
    image = ax.imshow(mat, cmap='Blues')
    for i in range(len(classes)):
        for j in range(len(classes)):
            couleur = 'white' if mat[i][j] > mat.max() / 2 else 'black'
            ax.text(j, i, mat[i][j], ha='center', va='center', fontsize=13, color=couleur)
    ax.set_xticks(range(len(classes)), classes, rotation=30)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel('classe prédite')
    ax.set_ylabel('classe réelle')
    ax.set_title(titre)
    fig.colorbar(image)
    st.pyplot(fig)
    plt.close(fig)


def afficher_extras_bayes(modele, features):
    st.subheader("Ce que le modèle a appris")
    st.write("**Probabilités a priori des classes** P(classe) :")
    priors = np.exp(modele.class_log_prior_) if hasattr(modele, 'class_log_prior_') else modele.class_prior_
    st.dataframe(pd.DataFrame({'classe': modele.classes_, 'P(classe)': np.round(priors, 4)}), hide_index=True)
    if hasattr(modele, 'theta_'):
        st.write("**Moyenne de chaque variable dans chaque classe** (paramètre μ de la loi normale) :")
        st.dataframe(pd.DataFrame(modele.theta_, index=modele.classes_, columns=features).round(3))


def afficher_extras_arbre(res):
    modele = res['modele']
    extras = res['extras']
    features = res['features']
    st.subheader("L'arbre")
    c1, c2, c3 = st.columns(3)
    c1.metric("Profondeur", modele.get_depth())
    c2.metric("Nombre de feuilles", modele.get_n_leaves())
    c3.metric("ccp_alpha utilisé", f"{extras['alpha']:.4f}")

    if 'courbe_alpha' in extras:
        courbe = extras['courbe_alpha']
        fig, ax1 = plt.subplots(figsize=(8, 3.5))
        ax1.plot(courbe['alpha'], courbe['F1 validation'], marker='o', label='F1 validation')
        ax1.axvline(extras['alpha'], color='red', linestyle='--', label='alpha choisi')
        ax1.set_xlabel('ccp_alpha')
        ax1.set_ylabel('F1 (validation)')
        ax2 = ax1.twinx()
        ax2.plot(courbe['alpha'], courbe['feuilles'], color='gray', alpha=0.5, label='nb feuilles')
        ax2.set_ylabel('nombre de feuilles')
        ax1.legend(loc='lower left')
        ax1.set_title("Élagage : F1 de validation et taille de l'arbre selon alpha")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Alpha choisi = celui qui donne le meilleur F1 sur la validation ; en cas d'égalité, le plus grand "
                   "(arbre le plus simple). Le test n'est jamais utilisé pour ce choix.")

    profondeur_affichee = st.slider("Profondeur affichée dans le dessin", 1, max(1, min(6, modele.get_depth())),
                                    min(3, max(1, modele.get_depth())))
    largeur = min(30, 4 * 2 ** profondeur_affichee)
    fig, ax = plt.subplots(figsize=(largeur, 3 + 2.2 * profondeur_affichee))
    plot_tree(modele, feature_names=features, class_names=[str(c) for c in modele.classes_], filled=True,
              rounded=True, max_depth=profondeur_affichee, fontsize=8, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Règles de l'arbre (si ... alors ...)"):
        st.code('\n'.join(regles_arbre(modele, features, max_niveau=6)), language=None)

    st.write("**Importance des variables** (combien chaque variable réduit l'impureté dans l'arbre) :")
    importance = pd.Series(modele.feature_importances_, index=features).sort_values(ascending=True)
    importance = importance[importance > 0]
    if len(importance) > 0:
        fig, ax = plt.subplots(figsize=(8, max(2, 0.35 * len(importance))))
        ax.barh(importance.index, importance.values, color='#4C72B0')
        ax.set_xlabel('importance')
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Choix de la racine calculé à la main (TP3)")
    st.caption("Pour chaque attribut : meilleur seuil selon le **gain ratio** (C4.5, le plus grand est le meilleur) et "
               "selon l'**indice de Gini** après division (CART, le plus petit est le meilleur). Calculé sur le train "
               "(au maximum 3000 lignes et 100 seuils par attribut pour rester rapide).")
    tableau = extras['tableau_racine']
    st.dataframe(tableau.round(4), hide_index=True)
    meilleur_gr = tableau.loc[tableau['gain ratio (C4.5)'].idxmax()]
    meilleur_g = tableau.loc[tableau['Gini après division (CART)'].idxmin()]
    racine = features[modele.tree_.feature[0]] if modele.tree_.node_count > 1 else '(aucune division)'
    st.markdown(f"- Meilleur attribut selon le gain ratio : **{meilleur_gr['attribut']}** ≤ {meilleur_gr['seuil (gain ratio)']:.3f}\n"
                f"- Meilleur attribut selon Gini : **{meilleur_g['attribut']}** ≤ {meilleur_g['seuil (Gini)']:.3f}\n"
                f"- Racine choisie par l'arbre sklearn : **{racine}**")


def afficher_extras_mlp(res):
    extras = res['extras']
    st.subheader("Apprentissage du réseau")
    c1, c2 = st.columns(2)
    c1.metric("Itérations effectuées", extras['n_iter'])
    c2.metric("Loss finale", f"{extras['loss'][-1]:.4f}")
    if extras['converge']:
        st.success("Le réseau a convergé avant d'atteindre le nombre maximum d'itérations.")
    else:
        st.warning("⚠️ Le réseau **n'a pas convergé** (ConvergenceWarning) : la loss diminuait encore quand on a atteint "
                   "le maximum d'itérations. Augmentez les itérations ou le taux d'apprentissage.")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(extras['loss'])
    ax.set_xlabel('itération')
    ax.set_ylabel('loss')
    ax.set_title("Courbe d'apprentissage")
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)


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

    classes = res['classes']
    mat = matrice_confusion(res['y_test'], res['y_pred'], classes)
    c1, c2 = st.columns([1, 1])
    with c1:
        afficher_matrice(mat, classes, f"Matrice de confusion - {res['nom_court']}")
    with c2:
        st.write("**Mesures par classe** (calculées à la main) :")
        par_classe = mesures_par_classe(mat, classes)
        st.dataframe(par_classe.round(4), hide_index=True)
        st.caption("Ligne = classe réelle, colonne = classe prédite. TP : bien classés, FP : prédits dans la classe "
                   "à tort, FN : exemples de la classe ratés.")

    if res['nom_court'].startswith('Naïve'):
        afficher_extras_bayes(res['modele'], res['features'])
    elif res['nom_court'] in ['C4.5', 'CART']:
        afficher_extras_arbre(res)
    elif res['nom_court'] == 'MLP':
        afficher_extras_mlp(res)

    st.subheader("Prédictions sur le test")
    tableau = res['df_test'][res['features'] + [cible]].copy().reset_index(drop=True)
    tableau['classe réelle'] = res['y_test']
    tableau['classe prédite'] = res['y_pred']
    if res['probas'] is not None:
        for i in range(len(res['modele'].classes_)):
            tableau[f"proba {res['modele'].classes_[i]}"] = np.round(res['probas'][:, i], 3)
    tableau['correct'] = tableau['classe réelle'] == tableau['classe prédite']
    tableau = tableau.drop(columns=[cible])
    seulement_erreurs = st.checkbox("Afficher seulement les erreurs")
    if seulement_erreurs:
        tableau = tableau[tableau['correct'] == False]
    st.dataframe(tableau.head(300))
    st.caption(f"{int((~(res['y_test'] == res['y_pred'])).sum())} erreur(s) sur {len(res['y_test'])} exemples de test.")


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
    nom_modele = st.radio("Algorithme", MODELES, horizontal=True)
    if nom_modele.startswith('KNN'):
        p = parametres_knn(donnees, classes, positive)
    elif nom_modele.startswith('Naïve'):
        p = parametres_bayes()
    elif nom_modele.startswith('Arbre'):
        p = parametres_arbre()
    else:
        p = parametres_mlp()

    if st.button("🚀 Entraîner et évaluer", type='primary'):
        with st.spinner("Entraînement en cours..."):
            res = entrainer(nom_modele, p, donnees, features, classes, positive)
        enregistrer_resultat(res, cible)
        # la signature permet de ne plus afficher un ancien résultat si les données ont changé
        res['signature'] = (st.session_state.nom_donnees, len(st.session_state.etapes), cible, tuple(features))
        st.session_state.res_classif = res

    res = st.session_state.get('res_classif')
    signature = (st.session_state.nom_donnees, len(st.session_state.etapes), cible, tuple(features))
    if res is not None and res.get('signature') == signature:
        st.divider()
        afficher_resultats(res, cible)
        st.caption("✅ Résultat enregistré pour la page **Comparaison**.")
