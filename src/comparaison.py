# Page 7 : comparaison de tous les modèles entraînés pendant la session

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

COULEURS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD']


def noms_uniques(tableau):
    # si le même modèle a été lancé plusieurs fois (ex : KNN k=3 et KNN k=5) on ajoute un numéro
    noms = []
    compte = {}
    for m in tableau['Modèle']:
        compte[m] = compte.get(m, 0) + 1
    vus = {}
    for m in tableau['Modèle']:
        if compte[m] > 1:
            vus[m] = vus.get(m, 0) + 1
            noms.append(f"{m} ({vus[m]})")
        else:
            noms.append(m)
    return noms


def ajouter_trophee(tableau, colonne):
    tableau = tableau.copy()
    tableau.insert(0, '🏆', ['🏆' if i == 0 else '' for i in range(len(tableau))])
    return tableau


def barres_groupees(tableau, mesures, titre, ymax=None):
    noms = list(tableau['Nom'])
    x = np.arange(len(mesures))
    largeur = 0.8 / len(noms)
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(mesures) * max(1, len(noms) / 3)), 4.5))
    for i in range(len(noms)):
        valeurs = [tableau.iloc[i][m] for m in mesures]
        barres = ax.bar(x + (i - (len(noms) - 1) / 2) * largeur, valeurs, largeur, label=noms[i], color=COULEURS[i % 10])
        if len(noms) <= 6:
            for b in barres:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2f}",
                        ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x, mesures)
    if ymax is not None:
        ax.set_ylim(0, ymax)
    ax.set_ylabel('score')
    ax.set_title(titre)
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


def train_contre_test(tableau, col_train, col_test, nom_mesure):
    noms = list(tableau['Nom'])
    x = np.arange(len(noms))
    fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(noms)), 4))
    ax.bar(x - 0.2, tableau[col_train], 0.4, label='train', color='#8C8C8C')
    ax.bar(x + 0.2, tableau[col_test], 0.4, label='test', color='#4C72B0')
    ax.set_xticks(x, noms, rotation=30, ha='right')
    ax.set_ylabel(nom_mesure)
    ax.set_title(f"{nom_mesure} sur le train et sur le test (un grand écart = surapprentissage)")
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


def verifier_meme_test(tableau):
    # pour que la comparaison soit juste, tous les modèles doivent être testés sur les mêmes lignes
    if tableau['Séparation'].nunique() > 1 or tableau['Lignes de test'].nunique() > 1:
        st.warning("⚠️ Ces modèles n'ont **pas tous été testés sur les mêmes lignes** (séparation ou nombre de lignes de "
                   "test différents, par exemple après une nouvelle étape de prétraitement). La comparaison n'est pas "
                   "tout à fait juste : relancez les modèles sur les mêmes données.")
    else:
        st.caption(f"✅ Tous les modèles ont été testés sur les mêmes {int(tableau['Lignes de test'].iloc[0])} lignes "
                   f"({tableau['Séparation'].iloc[0]}).")


# ---------------------------------------------------------------------------
def section_classification(resultats):
    st.header("🤖 Classification")
    for cible in resultats['Cible'].unique():
        tableau = resultats[resultats['Cible'] == cible].sort_values('F1-score', ascending=False).reset_index(drop=True)
        tableau['Nom'] = noms_uniques(tableau)
        st.subheader(f"Cible : {cible}  ({len(tableau)} modèle(s))")
        verifier_meme_test(tableau)

        tableau['Écart train − test'] = tableau['Accuracy train'] - tableau['Accuracy']
        colonnes = ['Nom', 'Paramètres', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'Accuracy train', 'Écart train − test']
        st.dataframe(ajouter_trophee(tableau[colonnes], 'F1-score').round(4), hide_index=True)
        st.caption("Classement selon le **F1-score** (il combine precision et recall, plus fiable que l'accuracy quand "
                   "les classes sont déséquilibrées).")

        barres_groupees(tableau, ['Accuracy', 'Precision', 'Recall', 'F1-score'], f"Comparaison des modèles ({cible})", 1.08)
        train_contre_test(tableau, 'Accuracy train', 'Accuracy', 'Accuracy')

        # conclusion automatique
        meilleur = tableau.iloc[0]
        meilleur_recall = tableau.loc[tableau['Recall'].idxmax()]
        plus_sur = tableau.loc[tableau['Écart train − test'].idxmax()]
        texte = [f"- **Meilleur modèle (F1-score) : {meilleur['Nom']}** avec F1 = {meilleur['F1-score']:.4f} "
                 f"et accuracy = {meilleur['Accuracy']:.4f} ({meilleur['Paramètres']})."]
        if meilleur_recall['Nom'] != meilleur['Nom']:
            texte.append(f"- Meilleur **recall** : {meilleur_recall['Nom']} ({meilleur_recall['Recall']:.4f}). "
                         "À préférer si rater un exemple positif est grave (ex : un malade non détecté).")
        if plus_sur['Écart train − test'] > 0.1:
            texte.append(f"- ⚠️ {plus_sur['Nom']} montre du **surapprentissage** : accuracy train "
                         f"{plus_sur['Accuracy train']:.3f} contre {plus_sur['Accuracy']:.3f} sur le test.")
        if len(tableau) > 1:
            ecart = tableau['F1-score'].max() - tableau['F1-score'].min()
            texte.append(f"- Écart entre le meilleur et le moins bon F1 : {ecart:.4f}.")
        st.markdown("**Conclusion :**\n" + '\n'.join(texte))
        st.divider()


def section_regression(resultats):
    st.header("📈 Régression")
    for cible in resultats['Cible'].unique():
        tableau = resultats[resultats['Cible'] == cible].sort_values('R²', ascending=False).reset_index(drop=True)
        tableau['Nom'] = noms_uniques(tableau)
        st.subheader(f"Cible : {cible}  ({len(tableau)} modèle(s))")
        verifier_meme_test(tableau)

        tableau['Écart train − test'] = tableau['R² train'] - tableau['R²']
        colonnes = ['Nom', 'Paramètres', 'R²', 'RMSE', 'MAE', 'MSE', 'R² train', 'Écart train − test']
        st.dataframe(ajouter_trophee(tableau[colonnes], 'R²').round(4), hide_index=True)
        st.caption("Classement selon le **R²** (part de la variance expliquée). RMSE et MAE sont dans l'unité de la cible : "
                   "plus ils sont petits, mieux c'est.")

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(tableau['Nom'][::-1], tableau['R²'][::-1], color=COULEURS[:len(tableau)][::-1])
            ax.set_xlabel('R² (test)')
            ax.set_title('R² : plus grand = meilleur')
            ax.grid(axis='x', alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(tableau['Nom'][::-1], tableau['RMSE'][::-1], color=COULEURS[:len(tableau)][::-1])
            ax.set_xlabel(f'RMSE (unité de {cible})')
            ax.set_title('RMSE : plus petit = meilleur')
            ax.grid(axis='x', alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
        train_contre_test(tableau, 'R² train', 'R²', 'R²')

        meilleur = tableau.iloc[0]
        texte = [f"- **Meilleur modèle : {meilleur['Nom']}** avec R² = {meilleur['R²']:.4f} : il explique "
                 f"{max(0, meilleur['R²']) * 100:.1f}% de la variance de {cible}, avec une erreur moyenne (MAE) de "
                 f"{meilleur['MAE']:.4f}."]
        simple = tableau[tableau['Modèle'] == 'Régression linéaire simple']
        multiple = tableau[tableau['Modèle'] == 'Régression linéaire multiple']
        mlp = tableau[tableau['Modèle'] == 'MLP (régression)']
        if len(simple) > 0 and len(multiple) > 0:
            texte.append(f"- Multiple ({multiple['R²'].max():.3f}) contre simple ({simple['R²'].max():.3f}) : utiliser "
                         f"plusieurs variables {'apporte' if multiple['R²'].max() > simple['R²'].max() else 'n’apporte pas'} "
                         "de l'information en plus.")
        if len(multiple) > 0 and len(mlp) > 0:
            gain = mlp['R²'].max() - multiple['R²'].max()
            if gain > 0.05:
                texte.append(f"- Le MLP fait mieux que la régression linéaire (+{gain:.3f} de R²) : la relation entre les "
                             "variables et la cible n'est **pas linéaire**.")
            elif gain < -0.05:
                texte.append("- Le MLP fait moins bien que la régression linéaire : la relation est plutôt linéaire, ou "
                             "il n'y a pas assez de données pour un réseau de neurones.")
        plus_sur = tableau.loc[tableau['Écart train − test'].idxmax()]
        if plus_sur['Écart train − test'] > 0.15:
            texte.append(f"- ⚠️ {plus_sur['Nom']} montre du **surapprentissage** : R² train {plus_sur['R² train']:.3f} "
                         f"contre {plus_sur['R²']:.3f} sur le test.")
        st.markdown("**Conclusion :**\n" + '\n'.join(texte))
        st.divider()


def section_clustering(resultats):
    st.header("🔵 Clustering")
    tableau = resultats.sort_values('Silhouette', ascending=False, na_position='last').reset_index(drop=True)
    tableau['Nom'] = noms_uniques(tableau)
    tableau['Nb clusters'] = tableau['Nb clusters'].astype(int)
    tableau['Lignes'] = tableau['Lignes'].astype(int)
    if 'Pureté' not in tableau.columns:
        tableau['Pureté'] = np.nan
    colonnes = ['Nom', 'Paramètres', 'Nb clusters', 'Silhouette', 'Pureté', 'Lignes']
    st.dataframe(ajouter_trophee(tableau[colonnes], 'Silhouette').round(4), hide_index=True)
    st.caption("Classement selon la **silhouette** (qualité des clusters sans connaître les classes). La **pureté** "
               "compare les clusters aux vraies classes (si une colonne de classe a été choisie).")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(tableau['Nom'][::-1], tableau['Silhouette'].fillna(0)[::-1], color=COULEURS[:len(tableau)][::-1])
        ax.set_xlabel('silhouette moyenne')
        ax.set_title('Silhouette : plus grande = clusters mieux séparés')
        ax.grid(axis='x', alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        if tableau['Pureté'].notnull().any():
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(tableau['Nom'][::-1], tableau['Pureté'].fillna(0)[::-1], color=COULEURS[:len(tableau)][::-1])
            ax.set_xlabel('pureté')
            ax.set_title('Pureté : correspondance avec les vraies classes')
            ax.grid(axis='x', alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

    meilleur = tableau.iloc[0]
    texte = [f"- **Meilleure silhouette : {meilleur['Nom']}** ({meilleur['Paramètres']}) avec "
             f"{meilleur['Silhouette']:.4f} et {int(meilleur['Nb clusters'])} clusters."]
    if tableau['Pureté'].notnull().any():
        pur = tableau.loc[tableau['Pureté'].idxmax()]
        texte.append(f"- **Meilleure pureté : {pur['Nom']}** ({pur['Pureté']:.4f}) : ce sont les clusters qui "
                     "correspondent le mieux aux vraies classes.")
        if pur['Nom'] != meilleur['Nom']:
            texte.append("- La meilleure silhouette et la meilleure pureté ne viennent pas du même modèle : des clusters "
                         "bien séparés ne correspondent pas forcément aux classes définies par l'humain.")
    texte.append("- Attention : comparer des silhouettes n'a de sens que pour les mêmes variables et la même normalisation.")
    st.markdown("**Conclusion :**\n" + '\n'.join(texte))


# ---------------------------------------------------------------------------
def render():
    st.header("🏆 Comparaison des modèles")
    resultats = st.session_state.get('resultats', [])
    if len(resultats) == 0:
        st.info("Aucun modèle n'a encore été entraîné. Lancez des modèles dans les pages **Classification**, "
                "**Régression** ou **Clustering** : chaque résultat est enregistré automatiquement ici.")
        return

    tout = pd.DataFrame(resultats)
    st.caption(f"{len(tout)} résultat(s) enregistré(s) pour les données : **{st.session_state.nom_donnees}**. "
               "Un même modèle relancé avec les mêmes paramètres remplace l'ancien résultat.")

    taches = [t for t in ['Classification', 'Régression', 'Clustering'] if t in list(tout['Tâche'])]
    choix = st.radio("Tâche", taches, horizontal=True)
    resultats_tache = tout[tout['Tâche'] == choix].dropna(axis=1, how='all')

    if choix == 'Classification':
        section_classification(resultats_tache)
    elif choix == 'Régression':
        section_regression(resultats_tache)
    else:
        section_clustering(resultats_tache)

    st.divider()
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Télécharger tous les résultats (CSV)", tout.to_csv(index=False).encode('utf-8'),
                       file_name="comparaison_modeles.csv", mime='text/csv')
    if c2.button("🗑️ Effacer tous les résultats"):
        st.session_state.resultats = []
        st.rerun()
