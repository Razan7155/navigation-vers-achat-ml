# %% [markdown]
# # De la navigation à l'achat
# ## Prédiction de l'intention d'achat et segmentation des sessions e-commerce
#
# **Projet de Machine Learning — Master ISI, S1 (2026–2027)** · Université Cadi Ayyad
# **Auteurs** : Razan EL BARKI, Chaymae LAHMAMA · **Encadrant** : M. Fahd Kalloubi
#
# ---
# ### Objectifs
# Ce notebook réalise l'intégralité de la proposition de projet :
#
# 1. **Classification supervisée** : prédire `Revenue` (achat / pas d'achat) à partir des caractéristiques agrégées d'une session.
# 2. **Apprentissage non supervisé** : identifier des profils de navigation (K-Means, hiérarchique, DBSCAN) sans jamais utiliser `Revenue` pour former les groupes.
#
# ### Plan
# | # | Section |
# |---|---------|
# | 1 | Données et analyse exploratoire |
# | 2 | Protocole expérimental, prétraitement, référence (Dummy) |
# | 3 | Classification : modèles linéaires, classificateurs de base, SVM et noyaux |
# | 4 | Réseaux de neurones (implémentation NumPy : rétropropagation, initialisations, optimiseurs, régularisation) |
# | 5 | Méthodes d'ensemble |
# | 6 | Sélection et extraction de variables |
# | 7 | Déséquilibre des classes et influence de `PageValues` |
# | 8 | Comparaison finale, seuil de décision, intervalles de confiance |
# | 9 | Analyse des erreurs et interprétabilité (SHAP) |
# | 10 | Apprentissage non supervisé (profils de navigation) |
# | 11 | Synthèse, limites et conclusion |
#
# **Protocole (conforme à la proposition)** : séparation stratifiée 80 % / 20 %, validation croisée stratifiée à 5 plis, toutes les transformations et sélections de variables ajustées *uniquement* sur les données d'entraînement (via des `Pipeline`), hyperparamètres optimisés dans la validation croisée, jeu de test utilisé une seule fois par modèle.
#
# > **Reproductibilité** : graine fixée (`SEED = 42`). Les calculs coûteux sont mis en cache dans `cache/` (mettre `FORCE = True` pour tout recalculer).

# %% [markdown]
# ## 0. Configuration

# %%
import os, time, warnings, math, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import joblib
from scipy import stats

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
FORCE = False                      # True => ignore le cache et recalcule tout
os.makedirs("cache", exist_ok=True); os.makedirs("figures", exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})
C_NEG, C_POS = "#5B7DB1", "#E07B39"

def savefig(name):
    """Enregistre la figure courante (pour le rapport) puis l'affiche."""
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", dpi=160, bbox_inches="tight"); plt.show()

def cached(name, fn):
    """Exécute fn() une seule fois et stocke le résultat dans cache/<name>.joblib."""
    path = f"cache/{name}.joblib"
    if os.path.exists(path) and not FORCE:
        return joblib.load(path)
    res = fn(); joblib.dump(res, path); return res

import sklearn
print("Python OK | numpy", np.__version__, "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__)

# %% [markdown]
# ## 1. Données et analyse exploratoire
# ### 1.1 Chargement
# Source : *Online Shoppers Purchasing Intention Dataset* — UCI ML Repository (ID 468), Sakar & Kastro (2018), licence CC BY 4.0.
# Le fichier est lu depuis `data/online_shoppers_intention.csv` ; à défaut, il est téléchargé via `ucimlrepo`.

# %%
DATA = "data/online_shoppers_intention.csv"
if os.path.exists(DATA):
    raw = pd.read_csv(DATA)
else:                                             # repli : téléchargement UCI
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=468)
    raw = pd.concat([ds.data.features, ds.data.targets], axis=1)
raw["Weekend"] = raw["Weekend"].astype(int)
raw["Revenue"] = raw["Revenue"].astype(int)
print("Dimensions :", raw.shape)
raw.head()

# %% [markdown]
# ### 1.2 Description et qualité des données
# Les variables se répartissent en 10 variables numériques et 7 variables catégorielles/binaires (+ la cible).
# Les variables `OperatingSystems`, `Browser`, `Region`, `TrafficType` sont stockées sous forme d'entiers mais ce sont des **codes nominaux** : elles seront traitées comme catégorielles.

# %%
NUM = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
       "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay"]
CAT = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]
TARGET = "Revenue"
LOG_COLS = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
            "ProductRelated", "ProductRelated_Duration", "PageValues"]     # variables à queue lourde
LIN_COLS = ["BounceRates", "ExitRates", "SpecialDay"]                        # déjà bornées dans [0, 1]
CAT_COLS = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
BIN_COLS = ["Weekend"]

quality = pd.DataFrame({
    "type": raw.dtypes.astype(str), "valeurs distinctes": raw.nunique(),
    "manquants": raw.isna().sum(), "% zéros": (raw.eq(0).mean() * 100).round(1)})
display(quality)
n_dup = raw.duplicated().sum()
print(f"\nValeurs manquantes (total) : {raw.isna().sum().sum()}")
print(f"Lignes entièrement dupliquées : {n_dup} ({n_dup/len(raw):.2%})")

# %% [markdown]
# **Constats** : aucune valeur manquante (conforme à la proposition) ; 125 lignes sont des doublons exacts. Comme le jeu de données décrit une session par utilisateur, ces doublons correspondent à des sessions très courtes et identiques (par ex. une seule page vue, durée nulle). Les conserver créerait un risque de **fuite entre entraînement et test** (même ligne des deux côtés) ; ils seront donc supprimés en §2 (un test de sensibilité est fourni en §7).

# %% [markdown]
# ### 1.3 Variable cible : déséquilibre

# %%
vc = raw[TARGET].value_counts().sort_index()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].bar(["Sans achat (False)", "Avec achat (True)"], vc.values, color=[C_NEG, C_POS])
for i, v in enumerate(vc.values): ax[0].text(i, v + 150, f"{v:,}".replace(",", " "), ha="center", fontweight="bold")
ax[0].set_title("Effectifs de la cible"); ax[0].set_ylabel("Sessions")
ax[1].pie(vc.values, labels=[f"False\n{vc[0]/len(raw):.1%}", f"True\n{vc[1]/len(raw):.1%}"],
          colors=[C_NEG, C_POS], startangle=90, wedgeprops=dict(width=0.45))
ax[1].set_title("Répartition")
savefig("01_target_distribution")
print(f"Ratio de déséquilibre : {vc[0]/vc[1]:.2f} : 1 -> l'exactitude seule est trompeuse (un modèle « toujours False » obtient {vc[0]/len(raw):.1%}).")

# %% [markdown]
# ### 1.4 Distributions des variables numériques
# Les variables de comptage et de durée sont fortement asymétriques et **inflatées en zéros** (sessions sans page de ce type). Une transformation `log(1+x)` sera appliquée avant la mise à l'échelle pour les modèles sensibles aux échelles (régression logistique, SVM, KNN, réseaux de neurones).

# %%
desc = raw[NUM].describe(percentiles=[.5, .95]).T
desc["asymétrie"] = raw[NUM].skew(); desc["% zéros"] = raw[NUM].eq(0).mean() * 100
display(desc.round(2))

fig, axes = plt.subplots(2, 5, figsize=(16, 5.5))
for ax, c in zip(axes.ravel(), NUM):
    x = raw[c]; nz = x[x > 0]
    ax.hist(np.log1p(x) if c in LOG_COLS else x, bins=40, color=C_NEG, alpha=.9)
    ax.set_title(("log1p(" + c + ")") if c in LOG_COLS else c, fontsize=9)
    ax.set_yscale("log")
fig.suptitle("Distributions (échelle verticale logarithmique)", y=1.02, fontweight="bold")
savefig("02_numeric_distributions")

# %% [markdown]
# ### 1.5 Valeurs atypiques
# Les valeurs extrêmes sont repérées par la règle de Tukey (1,5 × IQR). Dans ce contexte elles correspondent à des **comportements réels** (sessions longues d'utilisateurs très engagés), pas à des erreurs de saisie : elles sont **conservées** et leur influence est atténuée par la transformation logarithmique et par des modèles robustes (arbres, ensembles).

# %%
def tukey(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return ((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).mean() * 100
out = pd.DataFrame({"% hors bornes de Tukey": raw[NUM].apply(tukey), "max": raw[NUM].max(), "médiane": raw[NUM].median()})
display(out.round(2))

# %% [markdown]
# ### 1.6 Lien entre les variables catégorielles et l'achat
# Taux de conversion = part de sessions avec achat dans chaque modalité.

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
order_m = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
for ax, c in zip(axes.ravel(), ["Month", "VisitorType", "Weekend", "TrafficType", "Region", "Browser"]):
    t = raw.groupby(c)[TARGET].agg(["mean", "size"]).reset_index()
    if c == "Month": t["Month"] = pd.Categorical(t["Month"], order_m, ordered=True); t = t.sort_values("Month")
    ax.bar(t[c].astype(str), t["mean"] * 100, color=C_NEG)
    ax.axhline(raw[TARGET].mean() * 100, color=C_POS, ls="--", lw=1.2, label="moyenne globale")
    ax.set_title(f"Conversion par {c}"); ax.set_ylabel("%"); ax.tick_params(axis="x", rotation=45 if c in ("Month", "VisitorType") else 0)
axes[0, 0].legend()
savefig("03_conversion_by_category")

# Force du lien (V de Cramér) et test du khi-deux
rows = []
for c in CAT:
    ct = pd.crosstab(raw[c], raw[TARGET]); chi2, p, dof, _ = stats.chi2_contingency(ct)
    v = math.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    rows.append((c, ct.shape[0], chi2, p, v))
display(pd.DataFrame(rows, columns=["variable", "modalités", "khi²", "p-valeur", "V de Cramér"]).sort_values("V de Cramér", ascending=False).round(4))

# %% [markdown]
# ### 1.7 Lien entre les variables numériques et l'achat
# Test de Mann-Whitney (non paramétrique, adapté aux distributions asymétriques) ; la statistique est exprimée sous forme d'**AUC univariée** (probabilité qu'une session avec achat ait une valeur plus grande qu'une session sans achat ; 0,5 = aucun pouvoir discriminant).

# %%
rows = []
for c in NUM:
    a, b = raw.loc[raw[TARGET] == 1, c], raw.loc[raw[TARGET] == 0, c]
    u, p = stats.mannwhitneyu(a, b); rows.append((c, u / (len(a) * len(b)), p, a.median(), b.median()))
uni = pd.DataFrame(rows, columns=["variable", "AUC univariée", "p-valeur", "médiane (achat)", "médiane (sans achat)"]).sort_values("AUC univariée", ascending=False)
display(uni.round(4))

fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, c in zip(axes, ["PageValues", "ExitRates", "ProductRelated_Duration", "BounceRates"]):
    d = raw.assign(v=np.log1p(raw[c]) if c in LOG_COLS else raw[c], g=raw[TARGET].map({0: "Sans achat", 1: "Achat"}))
    sns.boxplot(data=d, x="g", y="v", ax=ax, palette=[C_NEG, C_POS], showfliers=False)
    ax.set_title(c); ax.set_xlabel(""); ax.set_ylabel("log1p" if c in LOG_COLS else "")
savefig("04_numeric_vs_target")

# %% [markdown]
# ### 1.8 Corrélations
# Corrélation de Spearman (robuste aux relations monotones non linéaires). On note de fortes corrélations entre les compteurs de pages et leurs durées, ainsi qu'entre `BounceRates` et `ExitRates` : de la **redondance** qui justifie la sélection/extraction de variables (§6).

# %%
corr = raw[NUM + [TARGET]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8.5, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8}, cbar_kws={"shrink": .8})
ax.set_title("Corrélations de Spearman")
savefig("05_correlation_heatmap")

# %% [markdown]
# ### 1.9 Le cas particulier de `PageValues`
# Selon la documentation UCI, `PageValues` est la valeur moyenne des pages visitées *avant* une transaction (mesure Google Analytics). Elle est donc **construite en partie à partir du résultat** : le bon score d'un modèle qui l'utilise est en partie « trop facile » dans une logique de prédiction *précoce*. La proposition prévoit une comparaison **avec et sans** cette variable (§7) ; la présente étude porte sur des **caractéristiques agrégées de session**, pas sur une prédiction dès le premier clic.

# %%
pv = raw.assign(PageValues_pos=np.where(raw.PageValues > 0, "PageValues > 0", "PageValues = 0"))
t = pv.groupby("PageValues_pos")[TARGET].agg(sessions="size", taux_conversion="mean", achats="sum")
t["part des sessions"] = t["sessions"] / len(raw); t["part des achats"] = t["achats"] / raw[TARGET].sum()
display(t.round(3))
tx = t["taux_conversion"]
print(f"-> Taux de conversion : {tx['PageValues > 0']:.1%} lorsque PageValues > 0 contre {tx['PageValues = 0']:.1%} lorsque PageValues = 0 ; "
      f"{t.loc['PageValues > 0','part des achats']:.0%} des achats ont une valeur non nulle. C'est la variable la plus discriminante du jeu de données.")
