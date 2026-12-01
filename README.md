# ⛏️ MineIt

**Load it. Clean it. Mine it.**

Projet Fouille de Données 2 : application Streamlit qui couvre tout le pipeline de fouille de données,
du chargement des données brutes jusqu'à la comparaison des modèles.

| Page | Contenu |
|---|---|
| 📂 Chargement | CSV, Excel, ARFF (Weka) — séparateur et encodage détectés automatiquement, 7 jeux d'exemple |
| 🧹 Prétraitement | 11 étapes de nettoyage, avec la séparation train/test au milieu (pas de fuite de données) |
| 📊 Visualisation | histogramme, boxplot, nuage de points, catégories, classes |
| 🤖 Classification | KNN, Naïve Bayes (gaussien, multinomial), C4.5, CART |
| 📈 Régression | linéaire simple, linéaire multiple |
| 🔵 Clustering | K-Means, K-Medoids, DBSCAN, AGNES, DIANA |
| 🏆 Comparaison | classement des modèles, graphiques et conclusion automatique |

Les modèles viennent de scikit-learn. Tout le reste (séparation train/test, normalisation, mesures
(accuracy, precision, recall, F1), R², silhouette, K-Means, K-Medoids, DIANA, ACP...) est programmé à la main.

## Lancer l'application

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Structure

```
app.py                 menu et navigation
src/etat.py            données gardées en mémoire, historique, annulation
src/chargement.py      import CSV / Excel / ARFF Weka (séparateur et encodage détectés) + exemples
src/nettoyage.py       fonctions de nettoyage (calculs)
src/pretraitement.py   page de prétraitement (affichage)
src/visualisation.py   graphiques
src/classification.py  page classification : données, séparation, mesures
src/regression.py      page régression : données, séparation, MSE / RMSE / MAE / R²
src/clustering.py      page clustering : normalisation, choix de k (coude + silhouette), profil, ACP, pureté
src/clustering_calculs.py  outils du clustering programmés à la main : distances, silhouette, ACP, k-distance, coude
src/algorithmes/       un fichier par algorithme (principe, paramètres, entraînement, affichage)
  knn.py                         KNN + recherche du meilleur k
  naive_bayes.py                 Naïve Bayes gaussien et multinomial
  arbre_decision.py              C4.5 / CART + élagage (ccp_alpha)
  regression_lineaire_simple.py  droite des moindres carrés
  regression_lineaire_multiple.py  régression multiple + influence des variables
  kmeans.py                      K-Means (programmé à la main)
  kmedoids.py                    K-Medoids (programmé à la main)
  dbscan.py                      DBSCAN + graphe k-distance
  agnes.py                       AGNES + dendrogramme
  diana.py                       DIANA (programmé à la main)
src/comparaison.py     comparaison de tous les modèles entraînés (tableaux, graphiques, conclusion)
src/mesures.py         fonctions programmées à la main (reprises des TPs) : séparation, normalisation,
                       matrice de confusion, accuracy / precision / recall / F1,
                       corrélation, moindres carrés, MSE / RMSE / MAE / R²
data/                  jeux de données d'exemple
```

## Prétraitement (dans l'ordre conseillé)

1. **Aperçu** : diagnostic automatique, qualité de chaque colonne, statistiques
2. **Texte & types** : valeurs manquantes déguisées ('NULL', 'unknown'...), uniformisation des catégories,
   conversion texte → nombre ('$7,525.63', '15%', '16122.71 DA'), conversion des dates
3. **Colonnes** : suppression des identifiants, colonnes constantes ou trop vides
4. **Doublons**
5. **Valeurs invalides** : zéros impossibles, règles minimum / maximum
6. **✂️ Séparation train/test** : stratifiée sur la classe (comme le TP3) ou simple (régression)
7. **Valeurs manquantes** : moyenne, médiane, mode, valeur fixe, suppression
8. **Valeurs aberrantes** : IQR ou Z-score, plafonnement ou suppression
9. **Encodage** : label encoding ou one-hot encoding
10. **Normalisation** : Min-Max ou Z-score
11. **Historique & export** : annuler une étape, réinitialiser, télécharger le CSV nettoyé

**Pourquoi séparer au milieu ?** Les étapes 1 à 5 ne calculent aucune statistique. Les étapes 7 à 10 calculent
des statistiques (médiane, bornes IQR, moyenne, écart-type) : après la séparation, elles sont calculées **sur le train
seulement** puis appliquées au train et au test. Le test reste ainsi des données « jamais vues » (pas de fuite de données).
Les doublons sont supprimés avant la séparation pour qu'une ligne et sa copie ne soient pas l'une dans le train
et l'autre dans le test.
