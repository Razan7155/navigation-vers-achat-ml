# %% [markdown]
# ## 2. Protocole expérimental, prétraitement et référence
# ### 2.1 Notations
# | Symbole | Signification |
# |---|---|
# | $x \in \mathbb{R}^d$ | vecteur d'entrée d'une session après prétraitement ($d$ variables) |
# | $y \in \{0, 1\}$ | cible `Revenue` (1 = achat, classe minoritaire / « positive ») |
# | $n$, $n_{tr}$, $n_{te}$ | taille du jeu complet, d'entraînement, de test |
# | $\theta$ | **paramètres** appris (coefficients, poids et biais, vecteurs support…) |
# | $\lambda$ (ou $C$, $k$, profondeur, taux d'apprentissage…) | **hyperparamètres**, fixés par validation croisée |
# | $\hat p(x)=P(y=1\mid x)$ | score / probabilité prédite ; décision $\hat y = \mathbb{1}[\hat p \ge \tau]$ avec seuil $\tau$ |
#
# ### 2.2 Nettoyage, séparation et validation croisée
# * Suppression des doublons exacts (anti-fuite).
# * Séparation **stratifiée 80 % / 20 %** (même proportion d'achats dans chaque partie).
# * Validation croisée **stratifiée à 5 plis** sur le jeu d'entraînement ; le jeu de test n'est utilisé qu'une fois par modèle, pour le résultat final.
# * **Tout** le prétraitement (log, mise à l'échelle, encodage, sélection, ACP, rééchantillonnage) est inclus dans un `Pipeline` : il est donc ajusté uniquement sur les plis d'entraînement (aucune fuite de données).

# %%
from sklearn.model_selection import (train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV,
                                     cross_val_predict, ParameterSampler)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
                             roc_auc_score, average_precision_score, confusion_matrix, roc_curve,
                             precision_recall_curve, matthews_corrcoef)

df = raw.drop_duplicates().reset_index(drop=True)
X, y = df.drop(columns=TARGET), df[TARGET].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

pd.DataFrame({"sessions": [len(df), len(Xtr), len(Xte)], "achats": [y.sum(), ytr.sum(), yte.sum()],
              "taux d'achat": [y.mean(), ytr.mean(), yte.mean()]},
             index=["Après dédoublonnage", "Entraînement (80 %)", "Test (20 %)"]).round(4)

# %% [markdown]
# ### 2.3 Prétraitement
# | Groupe | Variables | Traitement |
# |---|---|---|
# | Comptages / durées / `PageValues` (queue lourde) | 7 | $\log(1+x)$ puis standardisation |
# | Taux (`BounceRates`, `ExitRates`) et `SpecialDay` | 3 | standardisation |
# | Catégorielles nominales (mois, système, navigateur, région, trafic, type de visiteur) | 6 | encodage *one-hot* (modalités < 30 sessions regroupées en « rare ») |
# | Binaire (`Weekend`) | 1 | conservée telle quelle |
#
# Les arbres et ensembles reçoivent la même matrice (les transformations sont monotones, donc sans effet sur leurs partitions).

# %%
def make_prep(exclude=()):
    """Préprocesseur scikit-learn. `exclude` permet de retirer des variables (ex. PageValues, §7)."""
    log = [c for c in LOG_COLS if c not in exclude]
    lin = [c for c in LIN_COLS if c not in exclude]
    return ColumnTransformer([
        ("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), log),
        ("lin", StandardScaler(), lin),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False), CAT_COLS),
        ("bin", "passthrough", BIN_COLS)],
        verbose_feature_names_out=False, sparse_threshold=0.0)

prep_demo = make_prep().fit(Xtr)
FEATURES = list(prep_demo.get_feature_names_out())
print(f"{Xtr.shape[1]} variables brutes  ->  {len(FEATURES)} variables après prétraitement")
print(FEATURES[:12], "...")

# %% [markdown]
# ### 2.4 Cadre d'évaluation commun
# Pour chaque modèle : (1) réglage des hyperparamètres par recherche en grille ou aléatoire **à l'intérieur** de la validation croisée (critère : **PR-AUC**, adaptée à la classe minoritaire et indépendante du seuil) ; (2) scores *out-of-fold* (OOF) du meilleur réglage, qui servent à la fois à comparer les modèles en validation croisée et à choisir un seuil de décision (§8) ; (3) réentraînement sur tout l'entraînement ; (4) évaluation unique sur le test.
#
# Mesures : accuracy, précision, rappel, F1 (classe achat), Macro-F1, exactitude équilibrée, ROC-AUC, PR-AUC, matrice de confusion. L'attention porte sur la détection de la classe minoritaire (rappel, F1, PR-AUC).
#
# **Seuil par défaut** : 0,5 sur la probabilité (ou 0 sur la fonction de décision pour les SVM). Le déséquilibre est traité en priorité par **pondération des classes** (`class_weight="balanced"`).

# %%
RESULTS, TEST_SCORE, OOF, THR, MODELS, PARAMS = {}, {}, {}, {}, {}, {}

def get_score(model, X_):
    """Score continu : probabilité de la classe 1 si disponible, sinon fonction de décision."""
    if hasattr(model, "predict_proba"): return model.predict_proba(X_)[:, 1]
    return model.decision_function(X_)

def all_metrics(y_true, score, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y_true, pred), "Précision": precision_score(y_true, pred, zero_division=0),
            "Rappel": recall_score(y_true, pred), "F1": f1_score(y_true, pred), "Macro-F1": f1_score(y_true, pred, average="macro"),
            "Exact. équilibrée": balanced_accuracy_score(y_true, pred), "ROC-AUC": roc_auc_score(y_true, score),
            "PR-AUC": average_precision_score(y_true, score), "TN": tn, "FP": fp, "FN": fn, "TP": tp}

def fit_eval(slug, name, family, pipe, grid=None, n_iter=None, Xtrain=None, Xtest=None, keep_model=True, scoring="average_precision"):
    """Réglage (CV) + OOF + réentraînement + test. Résultat mis en cache sous `slug`."""
    Xa, Xb = (Xtr if Xtrain is None else Xtrain), (Xte if Xtest is None else Xtest)
    def job():
        t0 = time.time()
        if grid is None:
            best = clone(pipe); t1 = time.time(); best.fit(Xa, ytr); fit_t = time.time() - t1; params, cvs = {}, np.nan
        else:
            S = (RandomizedSearchCV(pipe, grid, n_iter=n_iter, random_state=SEED, scoring=scoring, cv=CV, n_jobs=1, refit=True)
                 if n_iter else GridSearchCV(pipe, grid, scoring=scoring, cv=CV, n_jobs=1, refit=True))
            S.fit(Xa, ytr); best, params, cvs, fit_t = S.best_estimator_, S.best_params_, S.best_score_, S.refit_time_
        proba = hasattr(best, "predict_proba")
        oof = cross_val_predict(clone(best), Xa, ytr, cv=CV, method="predict_proba" if proba else "decision_function")
        oof = oof[:, 1] if proba else oof
        sc = get_score(best, Xb)
        return dict(params=params, cv_search=cvs, oof=oof, score=sc, thr=0.5 if proba else 0.0,
                    fit_time=fit_t, total_time=time.time() - t0, model=best if keep_model else None)
    o = cached(slug, job)
    pred = (o["score"] >= o["thr"]).astype(int)
    m = all_metrics(yte, o["score"], pred)
    oof_pred = (o["oof"] >= o["thr"]).astype(int)
    m.update({"PR-AUC (CV)": average_precision_score(ytr, o["oof"]), "F1 (CV)": f1_score(ytr, oof_pred),
              "Temps fit (s)": o["fit_time"], "Temps réglage+CV (s)": o["total_time"], "Famille": family})
    RESULTS[name] = m; TEST_SCORE[name] = o["score"]; OOF[name] = o["oof"]; THR[name] = o["thr"]
    MODELS[name] = o["model"]; PARAMS[name] = o["params"]
    print(f"{name:<34s} PR-AUC test={m['PR-AUC']:.3f} | F1={m['F1']:.3f} | rappel={m['Rappel']:.3f} | précision={m['Précision']:.3f} | PR-AUC CV={m['PR-AUC (CV)']:.3f} | {o['total_time']:.0f}s")
    if o["params"]: print("   meilleurs hyperparamètres :", o["params"])
    return o

def results_table(families=None, sort="PR-AUC"):
    t = pd.DataFrame(RESULTS).T
    if families: t = t[t["Famille"].isin(families)]
    cols = ["Famille", "Accuracy", "Précision", "Rappel", "F1", "Macro-F1", "Exact. équilibrée", "ROC-AUC", "PR-AUC", "PR-AUC (CV)", "Temps fit (s)"]
    t = t[cols].sort_values(sort, ascending=False)
    num = [c for c in cols if c != "Famille"]; t[num] = t[num].astype(float)
    return t

def style_table(t):
    num = [c for c in t.columns if c != "Famille"]
    fmt = {c: "{:.3f}" for c in num}; fmt["Temps fit (s)"] = "{:.2f}"
    return t.style.format(fmt).background_gradient(cmap="Greens", subset=[c for c in ["F1", "PR-AUC", "ROC-AUC"] if c in t.columns])

# %% [markdown]
# ### 2.5 Références (Dummy Classifier)
# Deux références naïves : toujours prédire la classe majoritaire (`prior`) et tirage aléatoire selon les proportions (`stratified`). Tout modèle doit les dépasser nettement.

# %%
from sklearn.dummy import DummyClassifier
mk = lambda est: Pipeline([("prep", make_prep()), ("clf", est)])
fit_eval("dummy_prior", "Dummy (classe majoritaire)", "Référence", mk(DummyClassifier(strategy="prior")))
fit_eval("dummy_strat", "Dummy (tirage stratifié)", "Référence", mk(DummyClassifier(strategy="stratified", random_state=SEED)))
style_table(results_table(["Référence"]))
