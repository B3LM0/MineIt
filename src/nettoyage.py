# Fonctions de nettoyage et de transformation des données
# (ces fonctions ne font que du calcul, l'affichage est dans pretraitement.py)

import numpy as np
import pandas as pd


# valeurs qui veulent dire "pas de valeur" dans beaucoup de fichiers
MARQUEURS_MANQUANTS = ['', 'na', 'n/a', 'nan', 'null', 'none', 'unknown', 'inconnu',
                       '?', '-', '--', 'missing', 'nd', 'n.d.', '#n/a']

# l'ordre est important : pour "05/04/2023" on lit d'abord jour/mois (format français)
FORMATS_DATE = ['%Y-%m-%d', '%d/%m/%Y', '%d-%m-%Y', '%Y/%m/%d', '%d.%m.%Y', '%m/%d/%Y', '%m-%d-%Y',
                '%d-%b-%Y', '%d %b %Y', '%b %d, %Y', '%Y-%m-%d %H:%M:%S', '%d/%m/%Y %H:%M']

# mots dans le nom d'une colonne qui indiquent une donnée personnelle / un identifiant
MOTS_IDENTIFIANT = ['id', 'email', 'mail', 'phone', 'tel', 'telephone', 'name', 'nom', 'prenom', 'adresse', 'address']


# colonne ajoutée par la séparation train/test : elle vaut 'train' ou 'test' pour chaque ligne
COL_ENSEMBLE = '_ensemble_'


# ---------------------------------------------------------------------------
# Séparation train / test
# ---------------------------------------------------------------------------
def est_separe(df):
    return COL_ENSEMBLE in df.columns


def colonnes_donnees(df):
    # toutes les colonnes sauf la colonne train/test
    return [c for c in df.columns if c != COL_ENSEMBLE]


def lignes_train(df):
    # les statistiques (moyenne, médiane, bornes...) sont calculées seulement sur ces lignes
    # pour que le test reste des données "jamais vues" (pas de fuite de données)
    if est_separe(df):
        return df[df[COL_ENSEMBLE] == 'train']
    return df


def ajouter_separation(df, train_idx, test_idx):
    df = df.copy()
    ensemble = np.array(['train'] * len(df), dtype=object)
    ensemble[test_idx] = 'test'
    df[COL_ENSEMBLE] = ensemble
    return df


# ---------------------------------------------------------------------------
# Types des colonnes
# ---------------------------------------------------------------------------
def colonnes_numeriques(df):
    liste = []
    for c in colonnes_donnees(df):
        if pd.api.types.is_numeric_dtype(df[c]):
            liste.append(c)
    return liste


def colonnes_texte(df):
    liste = []
    for c in colonnes_donnees(df):
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
            liste.append(c)
    return liste


def type_colonne(df, c):
    if pd.api.types.is_bool_dtype(df[c]):
        return 'booléen'
    if pd.api.types.is_numeric_dtype(df[c]):
        return 'numérique'
    if pd.api.types.is_datetime64_any_dtype(df[c]):
        return 'date'
    return 'texte'


def est_entier(serie):
    # vrai si toutes les valeurs (non manquantes) sont des nombres entiers (ex : 1.0, 2.0, 3.0)
    valeurs = serie.dropna()
    if len(valeurs) == 0 or not pd.api.types.is_numeric_dtype(serie):
        return False
    return bool(np.all(valeurs == np.round(valeurs)))


def rapport_qualite(df):
    # un tableau avec les informations principales de chaque colonne
    lignes = []
    for c in colonnes_donnees(df):
        nb_manquantes = int(df[c].isnull().sum())
        exemples = df[c].dropna().unique()[:3]
        lignes.append({
            'colonne': c,
            'type': type_colonne(df, c),
            'manquantes': nb_manquantes,
            '% manquantes': round(nb_manquantes / len(df) * 100, 2) if len(df) > 0 else 0,
            'valeurs uniques': int(df[c].nunique()),
            'exemples': ', '.join([str(v) for v in exemples]),
        })
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------
# Marqueurs de valeurs manquantes ("NULL", "unknown", " "...)
# ---------------------------------------------------------------------------
def est_marqueur(valeur, marqueurs):
    if pd.isnull(valeur):
        return False
    return str(valeur).strip().lower() in marqueurs


def trouver_marqueurs(df):
    # compte combien de fois chaque marqueur apparait dans les colonnes texte
    compte = {}
    for c in colonnes_texte(df):
        for v in df[c].dropna():
            texte = str(v).strip().lower()
            if texte in MARQUEURS_MANQUANTS:
                cle = texte if texte != '' else '(vide / espaces)'
                compte[cle] = compte.get(cle, 0) + 1
    return compte


def remplacer_marqueurs(df, marqueurs):
    df = df.copy()
    marqueurs = [m.lower() for m in marqueurs]
    if '(vide / espaces)' in marqueurs:
        marqueurs.append('')
    for c in colonnes_texte(df):
        df[c] = df[c].apply(lambda v: np.nan if est_marqueur(v, marqueurs) else v)
    return df


# ---------------------------------------------------------------------------
# Texte : espaces, majuscules/minuscules, tirets
# ---------------------------------------------------------------------------
def nettoyer_texte(valeur, casse, remplacer_tirets):
    if pd.isnull(valeur):
        return valeur
    texte = str(valeur).strip()
    if remplacer_tirets:
        texte = texte.replace('-', ' ').replace('_', ' ')
    # remplacer plusieurs espaces par un seul
    texte = ' '.join(texte.split())
    if casse == 'minuscules':
        texte = texte.lower()
    elif casse == 'MAJUSCULES':
        texte = texte.upper()
    elif casse == 'Première Lettre En Majuscule':
        texte = texte.title()
    return texte


def uniformiser_texte(df, colonnes, casse, remplacer_tirets):
    df = df.copy()
    for c in colonnes:
        df[c] = df[c].apply(lambda v: nettoyer_texte(v, casse, remplacer_tirets))
    return df


def variantes_texte(df, max_uniques=100):
    # cherche les colonnes où la même catégorie est écrite de plusieurs façons
    # ex : "Cash", " cash", "CASH " -> 3 écritures pour 1 seule catégorie
    resultat = {}
    numeriques = colonnes_presque_numeriques(df)
    for c in colonnes_texte(df):
        if c in numeriques:
            continue   # ce sont des nombres écrits en texte, ils seront traités par la conversion
        uniques = df[c].dropna().unique()
        if len(uniques) > max_uniques:
            continue
        normalisees = set()
        for v in uniques:
            normalisees.add(nettoyer_texte(v, 'minuscules', True))
        if len(normalisees) < len(uniques):
            resultat[c] = (len(uniques), len(normalisees))
    return resultat


# ---------------------------------------------------------------------------
# Conversion en nombres ("$7,525.63", "16122.71 DA", "15%", " 42 ")
# ---------------------------------------------------------------------------
def convertir_nombre(valeur):
    if pd.isnull(valeur):
        return np.nan
    if isinstance(valeur, (int, float, np.integer, np.floating)):
        return float(valeur)

    texte = str(valeur).strip().lower()
    pourcentage = texte.endswith('%')

    # enlever les symboles de monnaie et le %
    for symbole in ['$', '€', '%', 'dzd', 'da', 'eur']:
        texte = texte.replace(symbole, '')
    # enlever les espaces (ex : "23 143.44"), y compris l'espace insécable
    texte = texte.replace(' ', '').replace('\xa0', '')

    # gestion de la virgule
    if ',' in texte and '.' in texte:
        texte = texte.replace(',', '')        # "7,525.63" -> 7525.63
    elif texte.count(',') == 1:
        texte = texte.replace(',', '.')       # "1,5" -> 1.5
    elif texte.count(',') > 1:
        texte = texte.replace(',', '')        # "1,000,000" -> 1000000

    try:
        nombre = float(texte)
    except ValueError:
        return np.nan

    if pourcentage:
        nombre = nombre / 100
    return nombre


def colonnes_presque_numeriques(df, seuil=0.8):
    # colonnes texte dont la plupart des valeurs sont en fait des nombres
    resultat = {}
    for c in colonnes_texte(df):
        valeurs = df[c].dropna()
        if len(valeurs) == 0:
            continue
        converties = valeurs.apply(convertir_nombre)
        taux = converties.notnull().sum() / len(valeurs)
        if taux >= seuil:
            resultat[c] = round(taux * 100, 2)
    return resultat


def convertir_colonnes_numeriques(df, colonnes):
    df = df.copy()
    for c in colonnes:
        df[c] = df[c].apply(convertir_nombre).astype(float)
    return df


# ---------------------------------------------------------------------------
# Dates (plusieurs formats dans la même colonne)
# ---------------------------------------------------------------------------
def lire_dates(serie):
    texte = serie.astype(str).str.strip()
    dates = pd.Series(pd.NaT, index=serie.index)
    # on essaie chaque format et on garde la première conversion qui marche
    for fmt in FORMATS_DATE:
        converties = pd.to_datetime(texte, format=fmt, errors='coerce')
        dates = dates.fillna(converties)
    return dates


def colonnes_dates_probables(df, seuil=0.8):
    resultat = []
    for c in colonnes_texte(df):
        valeurs = df[c].dropna()
        if len(valeurs) == 0:
            continue
        echantillon = valeurs.head(500)
        dates = lire_dates(echantillon)
        if dates.notnull().sum() / len(echantillon) >= seuil:
            resultat.append(c)
    return resultat


def convertir_date(df, colonne, garder_originale):
    df = df.copy()
    dates = lire_dates(df[colonne].where(df[colonne].notnull(), ''))
    nb_echecs = int((dates.isnull() & df[colonne].notnull()).sum())

    # on découpe la date en plusieurs colonnes numériques utilisables par les modèles
    df[colonne + '_annee'] = dates.dt.year
    df[colonne + '_mois'] = dates.dt.month
    df[colonne + '_jour'] = dates.dt.day
    df[colonne + '_jour_semaine'] = dates.dt.dayofweek   # 0 = lundi, 6 = dimanche

    if not garder_originale:
        df = df.drop(columns=[colonne])
    return df, nb_echecs


# ---------------------------------------------------------------------------
# Colonnes inutiles
# ---------------------------------------------------------------------------
def suggestions_colonnes(df):
    # renvoie {colonne: raison} pour les colonnes qu'on conseille de supprimer
    suggestions = {}
    n = len(df)
    numeriques_en_texte = colonnes_presque_numeriques(df)
    dates = colonnes_dates_probables(df)
    for c in colonnes_donnees(df):
        if c in dates:
            continue   # les dates seront converties, pas supprimées
        nb_uniques = df[c].nunique()
        if type_colonne(df, c) == 'texte' and c not in numeriques_en_texte:
            # on compte les vraies catégories (" Cash" et "cash" = 1 seule catégorie)
            nb_uniques = len(set(nettoyer_texte(v, 'minuscules', True) for v in df[c].dropna().unique()))
        nb_non_manquantes = df[c].notnull().sum()
        pct_manquantes = df[c].isnull().sum() / n * 100 if n > 0 else 0
        taux_uniques = nb_uniques / nb_non_manquantes if nb_non_manquantes > 0 else 0
        mots_du_nom = c.lower().replace('-', '_').replace(' ', '_').split('_')
        nom_identifiant = any(m in mots_du_nom for m in MOTS_IDENTIFIANT)
        est_texte = type_colonne(df, c) == 'texte' and c not in numeriques_en_texte

        if nb_uniques <= 1:
            suggestions[c] = "constante (une seule valeur, n'apporte aucune information)"
        elif pct_manquantes > 50:
            suggestions[c] = f"trop de valeurs manquantes ({pct_manquantes:.1f}%)"
        elif nom_identifiant and taux_uniques >= 0.5:
            suggestions[c] = "identifiant ou donnée personnelle (presque une valeur différente par ligne)"
        elif est_texte and taux_uniques >= 0.9:
            suggestions[c] = "identifiant ou texte libre (presque toutes les valeurs sont différentes)"
        elif est_texte and nb_uniques > 50:
            suggestions[c] = f"texte avec trop de catégories ({nb_uniques}), difficile à utiliser par un modèle"
        elif nom_identifiant and est_entier(df[c]) and taux_uniques >= 0.9:
            suggestions[c] = "probable identifiant (entiers tous différents), à vérifier"
    return suggestions


# ---------------------------------------------------------------------------
# Valeurs invalides (règles métier : quantité négative, note > 5, glucose = 0...)
# ---------------------------------------------------------------------------
def masque_invalides(df, colonne, mini, maxi):
    x = df[colonne]
    return x.notnull() & ((x < mini) | (x > maxi))


def appliquer_regle(df, colonne, mini, maxi, action):
    df = df.copy()
    invalides = masque_invalides(df, colonne, mini, maxi)
    if action == 'manquante':
        df.loc[invalides, colonne] = np.nan
    else:
        df = df[~invalides]
    return df, int(invalides.sum())


def zeros_en_manquants(df, colonnes):
    df = df.copy()
    total = 0
    for c in colonnes:
        total += int((df[c] == 0).sum())
        df.loc[df[c] == 0, c] = np.nan
    return df, total


# ---------------------------------------------------------------------------
# Valeurs manquantes
# ---------------------------------------------------------------------------
def supprimer_colonnes_vides(df, seuil_pct):
    colonnes = []
    train = lignes_train(df)
    for c in colonnes_donnees(df):
        if train[c].isnull().sum() / len(train) * 100 > seuil_pct:
            colonnes.append(c)
    return df.drop(columns=colonnes), colonnes


def valeur_imputation(df, colonne, methode, valeur_fixe=None):
    # la valeur de remplacement est calculée sur le train seulement (si les données sont séparées)
    train = lignes_train(df)
    if methode == 'moyenne':
        valeur = train[colonne].mean()
    elif methode == 'médiane':
        valeur = train[colonne].median()
    elif methode == 'mode (valeur la plus fréquente)':
        valeur = train[colonne].mode()[0]
    else:
        valeur = valeur_fixe
        if pd.api.types.is_numeric_dtype(df[colonne]):
            valeur = float(valeur_fixe)

    # si la colonne ne contient que des entiers (âge, quantité...) on arrondit la moyenne
    if methode in ['moyenne', 'médiane'] and est_entier(df[colonne]):
        valeur = round(valeur)
    return valeur


def imputer(df, colonne, methode, valeur_fixe=None):
    df = df.copy()
    if methode == 'supprimer les lignes':
        return df[df[colonne].notnull()]

    # la même valeur (calculée sur le train) remplit les trous du train ET du test
    valeur = valeur_imputation(df, colonne, methode, valeur_fixe)
    df[colonne] = df[colonne].fillna(valeur)
    return df


# ---------------------------------------------------------------------------
# Valeurs aberrantes (outliers)
# ---------------------------------------------------------------------------
def bornes_aberrantes(x, methode, parametre):
    x = x.dropna()
    if methode == 'IQR':
        q1 = x.quantile(0.25)
        q3 = x.quantile(0.75)
        iqr = q3 - q1
        bas = q1 - parametre * iqr
        haut = q3 + parametre * iqr
    else:  # Z-score
        moyenne = x.mean()
        ecart = x.std()
        bas = moyenne - parametre * ecart
        haut = moyenne + parametre * ecart
    return bas, haut


def compter_aberrantes(df, colonnes, methode, parametre):
    # les bornes sont calculées sur le train seulement (si les données sont séparées)
    train = lignes_train(df)
    lignes = []
    for c in colonnes:
        bas, haut = bornes_aberrantes(train[c], methode, parametre)
        nb = int(((df[c] < bas) | (df[c] > haut)).sum())
        lignes.append({'colonne': c, 'borne basse': round(bas, 3), 'borne haute': round(haut, 3),
                       'nb aberrantes': nb, '% aberrantes': round(nb / len(df) * 100, 2)})
    return pd.DataFrame(lignes)


def traiter_aberrantes(df, colonnes, methode, parametre, action):
    df = df.copy()
    train = lignes_train(df)
    a_supprimer = pd.Series(False, index=df.index)
    for c in colonnes:
        bas, haut = bornes_aberrantes(train[c], methode, parametre)
        if action == 'supprimer les lignes':
            a_supprimer = a_supprimer | (df[c] < bas) | (df[c] > haut)
        else:
            # plafonnement : les valeurs trop grandes prennent la valeur de la borne
            df[c] = df[c].clip(lower=bas, upper=haut)
    if action == 'supprimer les lignes':
        if est_separe(df):
            # on ne supprime que dans le train : le test représente des données réelles futures,
            # on n'a pas le droit de choisir quelles données futures on garde
            a_supprimer = a_supprimer & (df[COL_ENSEMBLE] == 'train')
        df = df[~a_supprimer]
    return df


# ---------------------------------------------------------------------------
# Encodage des variables catégorielles
# ---------------------------------------------------------------------------
# Remarque : la liste des catégories est prise sur toutes les lignes. Ce n'est pas une fuite de données,
# car on n'utilise aucune statistique (moyenne, fréquence...), seulement les noms des catégories possibles.
def encoder_label(df, colonne):
    df = df.copy()
    categories = sorted(df[colonne].dropna().astype(str).unique())
    correspondance = {}
    for i in range(len(categories)):
        correspondance[categories[i]] = i
    df[colonne] = df[colonne].apply(lambda v: correspondance[str(v)] if pd.notnull(v) else np.nan)
    return df, correspondance


def encoder_onehot(df, colonne, supprimer_premiere):
    df = df.copy()
    categories = sorted(df[colonne].dropna().astype(str).unique())
    if supprimer_premiere:
        categories = categories[1:]
    position = list(df.columns).index(colonne)
    valeurs = df[colonne].astype(str)
    df = df.drop(columns=[colonne])
    for i in range(len(categories)):
        nouvelle = colonne + '_' + categories[i]
        df.insert(position + i, nouvelle, (valeurs == categories[i]).astype(int))
    return df, categories


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def normaliser(df, colonnes, methode):
    # min, max, moyenne et écart-type sont calculés sur le train, puis appliqués au train ET au test
    df = df.copy()
    train = lignes_train(df)
    for c in colonnes:
        if methode == 'Min-Max':
            mini = train[c].min()
            maxi = train[c].max()
            if maxi != mini:
                df[c] = (df[c] - mini) / (maxi - mini)
        else:  # Z-score
            moyenne = train[c].mean()
            ecart = train[c].std()
            if ecart != 0:
                df[c] = (df[c] - moyenne) / ecart
    return df


# ---------------------------------------------------------------------------
# Diagnostic automatique
# ---------------------------------------------------------------------------
def diagnostic(df):
    # renvoie une liste de (problème, onglet où le corriger)
    problemes = []

    marqueurs = trouver_marqueurs(df)
    if len(marqueurs) > 0:
        total = sum(marqueurs.values())
        problemes.append((f"{total} valeurs du type 'NULL', 'unknown', 'N/A' ou vides cachées dans les colonnes texte",
                          "Texte & types"))

    variantes = variantes_texte(df)
    for c in variantes:
        avant, apres = variantes[c]
        problemes.append((f"Colonne **{c}** : {avant} écritures différentes pour seulement {apres} catégories "
                          f"(espaces, majuscules...)", "Texte & types"))

    numeriques = colonnes_presque_numeriques(df)
    for c in numeriques:
        problemes.append((f"Colonne **{c}** : stockée en texte mais {numeriques[c]}% des valeurs sont des nombres",
                          "Texte & types"))

    for c in colonnes_dates_probables(df):
        problemes.append((f"Colonne **{c}** : contient des dates à convertir", "Texte & types"))

    suggestions = suggestions_colonnes(df)
    for c in suggestions:
        problemes.append((f"Colonne **{c}** : {suggestions[c]}", "Colonnes"))

    nb_doublons = int(df.duplicated(subset=colonnes_donnees(df)).sum())
    if nb_doublons > 0:
        problemes.append((f"{nb_doublons} lignes en double", "Doublons"))

    for c in colonnes_numeriques(df):
        nb_zeros = int((df[c] == 0).sum())
        nom = c.lower()
        mots = ['glucose', 'pressure', 'bmi', 'insulin', 'skin', 'weight', 'height', 'poids', 'taille', 'tension']
        if nb_zeros > 0 and any(m in nom for m in mots):
            problemes.append((f"Colonne **{c}** : {nb_zeros} valeurs égales à 0, impossible physiquement "
                              f"(probablement des valeurs manquantes)", "Valeurs invalides"))

    if not est_separe(df):
        problemes.append(("Données pas encore séparées en train / test (à faire **avant** de traiter les valeurs "
                          "manquantes, les aberrantes et la normalisation)", "Séparation train/test"))

    nb_manquantes = int(df[colonnes_donnees(df)].isnull().sum().sum())
    if nb_manquantes > 0:
        problemes.append((f"{nb_manquantes} valeurs manquantes", "Valeurs manquantes"))

    texte = [c for c in colonnes_texte(df) if c not in suggestions]
    if len(texte) > 0:
        problemes.append((f"{len(texte)} colonne(s) texte à encoder avant d'utiliser les modèles", "Encodage"))

    return problemes
