# %% [markdown]
# ## 5. Méthodes d'ensemble
# Principe : combiner de nombreux apprenants faibles pour réduire la variance (*bagging*) ou le biais (*boosting*).
# * **Bagging** : arbres entraînés sur des échantillons bootstrap, prédictions moyennées.
# * **Random Forest** : bagging d'arbres + tirage aléatoire de variables à chaque coupure (décorrélation des arbres).
# * **Boosting** : apprenants ajoutés séquentiellement pour corriger les erreurs des précédents — **AdaBoost** (repondération des sessions mal classées) et **Gradient Boosting** par histogrammes (`HistGradientBoosting`, descente de gradient fonctionnelle sur la perte logistique).
#
# La pondération des classes est activée partout où elle existe.

# %%
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
fit_eval("bagging", "Bagging (arbres)", "Ensembles",
         mk(BaggingClassifier(DecisionTreeClassifier(class_weight="balanced", random_state=SEED), n_estimators=100, random_state=SEED)),
         grid={"clf__estimator__min_samples_leaf": [10, 30], "clf__max_samples": [0.5, 0.8]})

# %%
fit_eval("rf", "Random Forest", "Ensembles",
         mk(RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=SEED, n_jobs=1)),
         grid={"clf__max_depth": [6, 10, 16], "clf__min_samples_leaf": [3, 10, 25], "clf__max_features": ["sqrt", 0.3]}, n_iter=6)

# %%
fit_eval("ada", "AdaBoost", "Ensembles",
         mk(AdaBoostClassifier(DecisionTreeClassifier(class_weight="balanced"), learning_rate=0.5, random_state=SEED)),
         grid={"clf__estimator__max_depth": [1, 2, 3], "clf__n_estimators": [100, 250]})

# %%
fit_eval("hgb", "Gradient Boosting (hist.)", "Ensembles",
         mk(HistGradientBoostingClassifier(class_weight="balanced", early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, max_iter=400, random_state=SEED)),
         grid={"clf__learning_rate": [0.03, 0.06, 0.1], "clf__max_depth": [3, 5, None], "clf__min_samples_leaf": [20, 60],
               "clf__l2_regularization": [0, 1.0], "clf__max_leaf_nodes": [8, 15, 31]}, n_iter=8)
style_table(results_table(["Ensembles"]))

# %% [markdown]
# **Importance des variables (Random Forest, importance par impureté).** Comme l'importance par impureté favorise les variables continues, une interprétation plus fiable est donnée par SHAP en §9.

# %%
rf_pipe = MODELS["Random Forest"]; imp = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=FEATURES).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 4.6)); imp.head(15)[::-1].plot.barh(ax=ax, color=C_NEG)
ax.set_title("Random Forest — 15 variables les plus importantes"); ax.set_xlabel("importance (impureté moyenne)")
savefig("12_rf_importance")

# %% [markdown]
# ## 6. Sélection et extraction de variables
# Après prétraitement, le jeu compte 65 variables dont beaucoup sont redondantes ou peu informatives (modalités rares de navigateur, région…). On compare trois familles de sélection et une extraction :
# | Famille | Méthode | Principe |
# |---|---|---|
# | **Filtrage** | information mutuelle (MI) | garde les $k$ variables les plus informatives sur la cible, indépendamment du modèle |
# | **Emballage** | RFE (*Recursive Feature Elimination*) avec régression logistique | élimine récursivement la variable de plus faible coefficient |
# | **Embarquée** | régularisation $\ell_1$ ; importance des arbres (Random Forest) | sélection pendant l'apprentissage d'un modèle |
# | **Extraction** | ACP (PCA) | $k$ composantes principales (combinaisons linéaires non corrélées) |
#
# Pour une comparaison équitable, chaque méthode est insérée **dans le pipeline** (ajustée sur les plis d'entraînement uniquement) et évaluée avec deux modèles : régression logistique et Random Forest, pour $k\in\{5,10,20,30,45\}$ et sans sélection (65 variables).

# %%
from sklearn.model_selection import cross_validate
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE, SelectFromModel
from sklearn.decomposition import PCA
from functools import partial

lr_c = PARAMS["Régression logistique"]["clf__C"]
def evaluator(name):
    if name == "LogReg": return LogisticRegression(class_weight="balanced", C=lr_c, max_iter=2000)
    return RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=5, class_weight="balanced_subsample", random_state=SEED, n_jobs=1)

def selector(method, k):
    if method == "Filtrage (MI)": return SelectKBest(partial(mutual_info_classif, random_state=SEED), k=k)
    if method == "Emballage (RFE)": return RFE(LogisticRegression(class_weight="balanced", C=0.1, max_iter=1000), n_features_to_select=k, step=4)
    if method == "Embarquée (L1)": return SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", C=0.05), max_features=k, threshold=-np.inf)
    if method == "Embarquée (arbres)": return SelectFromModel(RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5, class_weight="balanced_subsample", random_state=SEED, n_jobs=1), max_features=k, threshold=-np.inf)
    if method == "Extraction (ACP)": return PCA(n_components=k, random_state=SEED)

KS = [5, 10, 20, 30, 45]
def fs_pipeline(method, k, ev, exclude=()):
    steps = [("prep", make_prep(exclude)), ("clf", evaluator(ev))] if method is None else [("prep", make_prep(exclude)), ("sel", selector(method, k)), ("clf", evaluator(ev))]
    return Pipeline(steps)

def fs_cv(method):
    rows = []
    for k in ([None] if method is None else KS):
        for ev in ["LogReg", "RandomForest"]:
            r = cross_validate(fs_pipeline(method, k, ev), Xtr, ytr, cv=CV, scoring={"ap": "average_precision", "f1": "f1", "rec": "recall"}, n_jobs=1)
            rows.append(dict(méthode=method or "Aucune (65 variables)", k=k or 65, évaluateur=ev, PR_AUC=r["test_ap"].mean(), PR_AUC_std=r["test_ap"].std(), F1=r["test_f1"].mean(), rappel=r["test_rec"].mean()))
    return pd.DataFrame(rows)

FS = {}
for m in [None, "Filtrage (MI)"]:
    FS[m] = cached(f"fs_{m}", lambda m=m: fs_cv(m))
print({str(k): len(v) for k, v in FS.items()})

# %%
for m in ["Emballage (RFE)", "Embarquée (L1)"]:
    FS[m] = cached(f"fs_{m}", lambda m=m: fs_cv(m))
print("ok")

# %%
for m in ["Embarquée (arbres)", "Extraction (ACP)"]:
    FS[m] = cached(f"fs_{m}", lambda m=m: fs_cv(m))
FSD = pd.concat(FS.values(), ignore_index=True)
base = FSD[FSD["méthode"].str.startswith("Aucune")].set_index("évaluateur")["PR_AUC"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=False)
for ax, ev in zip(axes, ["LogReg", "RandomForest"]):
    for m, c in zip([k for k in FSD["méthode"].unique() if not k.startswith("Aucune")], sns.color_palette("deep", 5)):
        d = FSD[(FSD["méthode"] == m) & (FSD["évaluateur"] == ev)].sort_values("k"); ax.plot(d["k"], d["PR_AUC"], marker="o", label=m, color=c)
    ax.axhline(base[ev], color="k", ls="--", lw=1, label="65 variables"); ax.set_title(f"PR-AUC en validation croisée — {ev}"); ax.set_xlabel("nombre de variables conservées $k$"); ax.set_xticks(KS)
axes[0].set_ylabel("PR-AUC (moyenne sur 5 plis)"); axes[1].legend(fontsize=8)
savefig("13_feature_selection_cv")
display(FSD.pivot_table(index=["méthode", "k"], columns="évaluateur", values=["PR_AUC", "F1"]).round(3))

# %% [markdown]
# ### 6.1 Variables sélectionnées par chaque méthode ($k=10$)
# Ajustement sur l'ensemble de l'entraînement (le test n'est pas utilisé) pour comparer les sélections.

# %%
prep_full = make_prep().fit(Xtr); Ztrain = prep_full.transform(Xtr)
sel_sets = {}
for m in ["Filtrage (MI)", "Emballage (RFE)", "Embarquée (L1)", "Embarquée (arbres)"]:
    s = selector(m, 10).fit(Ztrain, ytr); sel_sets[m] = set(np.array(FEATURES)[s.get_support()])
allf = sorted(set().union(*sel_sets.values()), key=lambda f: -sum(f in v for v in sel_sets.values()))
M = pd.DataFrame({m: [int(f in v) for f in allf] for m, v in sel_sets.items()}, index=allf)
M["nb méthodes"] = M.sum(axis=1); M = M.sort_values("nb méthodes", ascending=False)
fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(M) + 1.5))
sns.heatmap(M.drop(columns="nb méthodes"), cmap="Blues", cbar=False, linewidths=.5, linecolor="white", ax=ax, annot=True, fmt="d")
ax.set_title("Variables retenues ($k=10$) par méthode")
savefig("14_selected_features")
print("Variables retenues par les 4 méthodes :", [str(f) for f in M.index[M["nb méthodes"] == 4]])

# %% [markdown]
# ### 6.2 Extraction : analyse en composantes principales (ACP)
# L'ACP projette les variables standardisées sur les axes de variance maximale. Variance expliquée cumulée, plan factoriel (PC1, PC2) coloré par achat, et variables contribuant le plus aux deux premières composantes.

# %%
pca = PCA(random_state=SEED).fit(Ztrain); cum = np.cumsum(pca.explained_variance_ratio_)
n90, n95 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)
P = pca.transform(Ztrain)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
axes[0].plot(range(1, len(cum) + 1), cum, marker=".", color=C_NEG); axes[0].axhline(.95, color="k", ls=":", lw=1)
axes[0].set_title(f"Variance cumulée ({n90} comp. → 90 %, {n95} comp. → 95 %)"); axes[0].set_xlabel("nombre de composantes")
idx = np.random.RandomState(0).permutation(len(P))[:4000]
axes[1].scatter(P[idx, 0], P[idx, 1], c=np.where(ytr[idx] == 1, C_POS, C_NEG), s=6, alpha=.5)
axes[1].set_title("Plan factoriel PC1–PC2 (orange = achat)"); axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})"); axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
load = pd.DataFrame(pca.components_[:2].T, index=FEATURES, columns=["PC1", "PC2"]); top = load.reindex(load["PC1"].abs().sort_values(ascending=False).index[:8])
top[::-1].plot.barh(ax=axes[2], color=[C_NEG, C_POS]); axes[2].set_title("Contributions principales (PC1, PC2)")
savefig("15_pca")
print(f"PC1 est dominée par : {[str(f) for f in load['PC1'].abs().sort_values(ascending=False).index[:5]]} ; "
      f"{n95} composantes suffisent pour 95 % de la variance (contre {len(FEATURES)} variables).")

# %% [markdown]
# ### 6.3 Évaluation sur le test : variables initiales, sélectionnées ou transformées
# Pour chaque méthode, le $k$ qui maximise la PR-AUC en validation croisée (par évaluateur) est retenu, puis le pipeline est réentraîné sur tout l'entraînement et évalué **une fois** sur le test.

# %%
def fs_test():
    rows = []
    for ev in ["LogReg", "RandomForest"]:
        for m in FSD["méthode"].unique():
            d = FSD[(FSD["méthode"] == m) & (FSD["évaluateur"] == ev)]; r = d.loc[d["PR_AUC"].idxmax()]
            pipe = fs_pipeline(None if m.startswith("Aucune") else m, int(r["k"]), ev).fit(Xtr, ytr)
            sc = pipe.predict_proba(Xte)[:, 1]; met = all_metrics(yte, sc, (sc >= .5).astype(int))
            rows.append(dict(évaluateur=ev, méthode=m, k=int(r["k"]), PR_AUC_CV=r["PR_AUC"], **{k: met[k] for k in ["PR-AUC", "ROC-AUC", "F1", "Rappel", "Précision"]}))
    return pd.DataFrame(rows)
FST = cached("fs_test", fs_test)
display(FST.round(3).style.background_gradient(cmap="Greens", subset=["PR-AUC", "F1"]).format({c: "{:.3f}" for c in ["PR_AUC_CV", "PR-AUC", "ROC-AUC", "F1", "Rappel", "Précision"]}))
