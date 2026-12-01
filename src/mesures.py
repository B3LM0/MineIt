# Fonctions de calcul programmées à la main (reprises des TPs)
# On utilise sklearn seulement pour les modèles, tout le reste est ici.

import numpy as np
import pandas as pd

# graine aléatoire fixe : la séparation train/test est toujours la même (résultats reproductibles)
SEED = 26


# ---------------------------------------------------------------------------
# Séparation train / test (repris du TP3 et du TP4)
# ---------------------------------------------------------------------------
def separer_indices(nb_lignes, test_size=0.2, seed=SEED, y=None):
    # si y est donné (classification) : on mélange chaque classe séparément pour garder
    # les mêmes proportions de classes dans le train et le test (TP3)
    # sinon (régression) : on mélange simplement toutes les lignes (TP4)
    np.random.seed(seed)
    train_idx = []
    test_idx = []

    if y is None:
        groupes = [np.arange(nb_lignes)]
    else:
        y = np.array(y).astype(str)
        groupes = [np.where(y == c)[0] for c in np.unique(y)]

    for indices in groupes:
        indices = np.array(indices)
        np.random.shuffle(indices)
        n_test = int(round(len(indices) * test_size))
        test_idx += list(indices[:n_test])
        train_idx += list(indices[n_test:])

    np.random.shuffle(train_idx)
    np.random.shuffle(test_idx)
    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)


# ---------------------------------------------------------------------------
# Normalisation calculée sur le train et appliquée au train et au test (repris du TP5)
# ---------------------------------------------------------------------------
def normaliser_zscore(X_train, X_test):
    moyennes = X_train.mean(axis=0)
    ecarts = X_train.std(axis=0)
    ecarts[ecarts == 0] = 1   # pour éviter la division par 0
    return (X_train - moyennes) / ecarts, (X_test - moyennes) / ecarts


def normaliser_minmax(X_train, X_test):
    # utilisé pour Multinomial Naive Bayes qui n'accepte pas les valeurs négatives (TP2)
    mini = X_train.min(axis=0)
    maxi = X_train.max(axis=0)
    etendue = maxi - mini
    etendue[etendue == 0] = 1
    X_train_n = (X_train - mini) / etendue
    X_test_n = (X_test - mini) / etendue
    # une valeur du test peut être plus petite que le minimum du train -> négative -> on la met à 0
    X_test_n = np.clip(X_test_n, 0, None)
    return X_train_n, X_test_n


# ---------------------------------------------------------------------------
# Mesures de classification (repris du TP1, TP3 et TP5)
# ---------------------------------------------------------------------------
def matrice_confusion(y_vrai, y_pred, classes):
    # ligne = classe réelle, colonne = classe prédite
    n = len(classes)
    mat = np.zeros((n, n), dtype=int)
    for i in range(len(y_vrai)):
        ligne = classes.index(y_vrai[i])
        col = classes.index(y_pred[i])
        mat[ligne][col] += 1
    return mat


def accuracy(y_vrai, y_pred):
    bonnes = 0
    for i in range(len(y_vrai)):
        if y_vrai[i] == y_pred[i]:
            bonnes += 1
    return bonnes / len(y_vrai)


def mesures_par_classe(mat, classes):
    # pour chaque classe c : on la considère comme "positive" et toutes les autres comme "négatives"
    n = len(classes)
    lignes = []
    for c in range(n):
        TP = mat[c][c]
        FP = sum(mat[l][c] for l in range(n)) - TP   # colonne c sans la diagonale
        FN = sum(mat[c][k] for k in range(n)) - TP   # ligne c sans la diagonale
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        lignes.append({'classe': classes[c], 'TP': TP, 'FP': FP, 'FN': FN,
                       'Precision': precision, 'Recall': recall, 'F1-score': f1,
                       'nb exemples': TP + FN})
    return pd.DataFrame(lignes)


def calculer_mesures(y_vrai, y_pred, classes, classe_positive=None):
    # binaire : precision / recall / F1 de la classe positive (comme TP1, TP2, TP5)
    # multi-classes : moyenne des classes (macro), comme le TP3
    mat = matrice_confusion(y_vrai, y_pred, classes)
    par_classe = mesures_par_classe(mat, classes)
    res = {'Accuracy': accuracy(y_vrai, y_pred)}
    if classe_positive is not None:
        ligne = par_classe[par_classe['classe'] == classe_positive].iloc[0]
        res['Precision'] = ligne['Precision']
        res['Recall'] = ligne['Recall']
        res['F1-score'] = ligne['F1-score']
    else:
        res['Precision'] = par_classe['Precision'].mean()
        res['Recall'] = par_classe['Recall'].mean()
        res['F1-score'] = par_classe['F1-score'].mean()
    return res


# ---------------------------------------------------------------------------
# Entropie, gain ratio (C4.5) et indice de Gini (CART) (repris du TP3)
# ---------------------------------------------------------------------------
def entropie(y):
    total = len(y)
    h = 0
    for c in np.unique(y):
        p = np.sum(y == c) / total
        h = h - p * np.log2(p)
    return h


def gain_ratio(x, y, seuil):
    gauche = y[x <= seuil]
    droite = y[x > seuil]
    n = len(y)
    pg = len(gauche) / n
    pd_ = len(droite) / n
    if pg == 0 or pd_ == 0:
        return 0
    gain = entropie(y) - (pg * entropie(gauche) + pd_ * entropie(droite))
    split_info = -(pg * np.log2(pg) + pd_ * np.log2(pd_))
    return gain / split_info


def gini(y):
    total = len(y)
    g = 1
    for c in np.unique(y):
        p = np.sum(y == c) / total
        g = g - p ** 2
    return g


def gini_division(x, y, seuil):
    gauche = y[x <= seuil]
    droite = y[x > seuil]
    n = len(y)
    return len(gauche) / n * gini(gauche) + len(droite) / n * gini(droite)


def seuils_candidats(x, max_seuils=100):
    # seuils candidats = milieu entre deux valeurs consécutives (TP3)
    valeurs = np.unique(x)
    seuils = (valeurs[:-1] + valeurs[1:]) / 2
    # s'il y a trop de valeurs différentes on prend seulement quelques seuils (sinon c'est trop long)
    if len(seuils) > max_seuils:
        seuils = np.unique(np.quantile(x, np.linspace(0, 1, max_seuils + 2)[1:-1]))
    return seuils


def tableau_racine(X, y, noms, max_lignes=3000, seed=SEED):
    # pour chaque attribut : meilleur seuil selon le gain ratio (C4.5) et selon Gini (CART)
    # c'est le calcul que fait l'arbre pour choisir la division à la racine
    if len(y) > max_lignes:
        np.random.seed(seed)
        choix = np.random.choice(len(y), max_lignes, replace=False)
        X = X[choix]
        y = y[choix]

    lignes = []
    for i in range(len(noms)):
        x = X[:, i]
        meilleur_gr = 0
        seuil_gr = None
        meilleur_g = 1
        seuil_g = None
        for s in seuils_candidats(x):
            gr = gain_ratio(x, y, s)
            if gr > meilleur_gr:
                meilleur_gr = gr
                seuil_gr = s
            g = gini_division(x, y, s)
            if g < meilleur_g:
                meilleur_g = g
                seuil_g = s
        lignes.append({'attribut': noms[i], 'seuil (gain ratio)': seuil_gr, 'gain ratio (C4.5)': meilleur_gr,
                       'seuil (Gini)': seuil_g, 'Gini après division (CART)': meilleur_g})
    return pd.DataFrame(lignes)


def regles_arbre(modele, noms, noeud=0, niveau=0, max_niveau=6, lignes=None):
    # affichage de l'arbre sous forme de règles si ... alors ... (repris du TP3)
    if lignes is None:
        lignes = []
    t = modele.tree_
    decalage = "|   " * niveau
    if t.children_left[noeud] == -1:   # feuille
        classe = modele.classes_[np.argmax(t.value[noeud])]
        lignes.append(decalage + f"--> classe : {classe} ({t.n_node_samples[noeud]} exemples)")
    elif niveau >= max_niveau:
        lignes.append(decalage + "...")
    else:
        nom = noms[t.feature[noeud]]
        seuil = t.threshold[noeud]
        lignes.append(decalage + f"si {nom} <= {seuil:.3f} :")
        regles_arbre(modele, noms, t.children_left[noeud], niveau + 1, max_niveau, lignes)
        lignes.append(decalage + f"si {nom} > {seuil:.3f} :")
        regles_arbre(modele, noms, t.children_right[noeud], niveau + 1, max_niveau, lignes)
    return lignes


# ---------------------------------------------------------------------------
# Mesures de régression (repris du TP4)
# ---------------------------------------------------------------------------
def mesures_regression(y_vrai, y_pred):
    y_vrai = np.array(y_vrai, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    erreurs = y_vrai - y_pred
    mse = np.mean(erreurs ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(erreurs))
    total = np.sum((y_vrai - np.mean(y_vrai)) ** 2)
    r2 = 1 - np.sum(erreurs ** 2) / total if total > 0 else 0.0
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2}


# ---------------------------------------------------------------------------
# Corrélation (repris du TP4)
# ---------------------------------------------------------------------------
def correlation(x, y):
    # coefficient de corrélation de Pearson entre deux listes de valeurs
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    mx = np.mean(x)
    my = np.mean(y)
    numerateur = np.sum((x - mx) * (y - my))
    denominateur = np.sqrt(np.sum((x - mx) ** 2)) * np.sqrt(np.sum((y - my) ** 2))
    if denominateur == 0:
        return 0.0
    return numerateur / denominateur


def matrice_correlation(df, colonnes):
    n = len(colonnes)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            # on garde seulement les lignes où les deux valeurs existent
            paire = df[[colonnes[i], colonnes[j]]].dropna()
            mat[i][j] = correlation(paire.iloc[:, 0], paire.iloc[:, 1])
    return pd.DataFrame(mat, index=colonnes, columns=colonnes)


def droite_moindres_carres(x, y):
    # Y = aX + b avec la méthode des moindres carrés (repris du TP4)
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    moy_x = np.mean(x)
    moy_y = np.mean(y)
    a = np.sum((x - moy_x) * (y - moy_y)) / np.sum((x - moy_x) ** 2)
    b = moy_y - a * moy_x
    return a, b
