# %% [markdown]
# ## 7. Déséquilibre des classes et influence de `PageValues`
# ### 7.1 Stratégies face au déséquilibre
# Priorité proposée : la **pondération des classes** ($w_c=n/(2n_c)$ : une erreur sur la classe achat « coûte » environ 5,5 fois plus). Des alternatives de **rééchantillonnage** sont testées **uniquement dans les plis d'entraînement** grâce au `Pipeline` de `imbalanced-learn` : sur-échantillonnage aléatoire, SMOTE (interpolation de nouvelles sessions achat entre voisins), sous-échantillonnage aléatoire. *Limite* : SMOTE interpole aussi les colonnes *one-hot*, ce qui produit des valeurs fractionnaires pour les modalités.

# %%
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

def make_clf(ev, weighted):
    cw = "balanced" if weighted else None
    if ev == "LogReg": return LogisticRegression(class_weight=cw, C=lr_c, max_iter=2000)
    return RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=5, class_weight="balanced_subsample" if weighted else None, random_state=SEED, n_jobs=1)

STRAT = {"Aucune correction": (None, False), "Pondération des classes": (None, True),
         "Sur-échantillonnage aléatoire": (RandomOverSampler(random_state=SEED), False),
         "SMOTE": (SMOTE(random_state=SEED), False), "Sous-échantillonnage aléatoire": (RandomUnderSampler(random_state=SEED), False)}

def exp_imbalance():
    rows = []
    for ev in ["LogReg", "RandomForest"]:
        for name, (samp, w) in STRAT.items():
            steps = [("prep", make_prep())] + ([("samp", samp)] if samp is not None else []) + [("clf", make_clf(ev, w))]
            pipe = ImbPipeline(steps)
            cvr = cross_validate(pipe, Xtr, ytr, cv=CV, scoring={"ap": "average_precision", "f1": "f1", "rec": "recall", "prec": "precision"}, n_jobs=1)
            pipe.fit(Xtr, ytr); sc = pipe.predict_proba(Xte)[:, 1]; m = all_metrics(yte, sc, (sc >= .5).astype(int))
            rows.append(dict(évaluateur=ev, stratégie=name, PR_AUC_CV=cvr["test_ap"].mean(), F1_CV=cvr["test_f1"].mean(),
                             **{"PR-AUC": m["PR-AUC"], "F1": m["F1"], "Rappel": m["Rappel"], "Précision": m["Précision"], "ROC-AUC": m["ROC-AUC"]}))
    return pd.DataFrame(rows)
IMB = cached("imbalance", exp_imbalance)
display(IMB.round(3).style.background_gradient(cmap="Greens", subset=["F1", "PR-AUC"]).format({c: "{:.3f}" for c in IMB.columns[2:]}))

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, ev in zip(axes, ["LogReg", "RandomForest"]):
    d = IMB[IMB["évaluateur"] == ev].set_index("stratégie")[["Précision", "Rappel", "F1", "PR-AUC"]]
    d.plot.bar(ax=ax, width=.8, color=sns.color_palette("deep", 4)); ax.set_title(f"Stratégies de déséquilibre — {ev} (test, seuil 0,5)")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=25); ax.set_ylim(0, 1); ax.legend(fontsize=8, ncol=4, loc="lower center")
savefig("16_imbalance_strategies")

# %% [markdown]
# **Lecture.** La PR-AUC (qualité du *classement*) varie peu selon la stratégie : corriger le déséquilibre **déplace le compromis précision / rappel au seuil 0,5** plutôt que d'améliorer l'information utilisée. Rééchantillonnage et pondération produisent des effets proches ; la pondération est plus simple, plus rapide et ne crée pas de sessions artificielles — d'où son choix comme traitement principal. Le compromis peut aussi être ajusté a posteriori par le seuil de décision (§8).

# %% [markdown]
# ### 7.2 Influence de `PageValues` : avec / sans
# `PageValues` est construite à partir d'un indicateur lié à la transaction (cf. §1.9) ; la retirer simule une situation où cette information n'est pas disponible. Les meilleurs modèles de chaque famille sont **réentraînés sans** cette variable (mêmes hyperparamètres), puis comparés sur le test.

# %%
PV_MODELS = ["Régression logistique", "SVM RBF", "Random Forest", "Gradient Boosting (hist.)", "MLP (1 couche cachée)", "Réseau profond (+Dropout)"]
def exp_pv():
    rows = []
    for nm in PV_MODELS:
        est = clone(MODELS[nm]); est.set_params(prep=make_prep(exclude=["PageValues"])); est.fit(Xtr, ytr)
        sc = get_score(est, Xte); thr = THR[nm]; m = all_metrics(yte, sc, (sc >= thr).astype(int))
        base = RESULTS[nm]
        rows.append(dict(modèle=nm, **{f"{k} (avec)": base[k] for k in ["PR-AUC", "ROC-AUC", "F1", "Rappel", "Précision"]},
                         **{f"{k} (sans)": m[k] for k in ["PR-AUC", "ROC-AUC", "F1", "Rappel", "Précision"]}))
    return pd.DataFrame(rows).set_index("modèle")
PV = cached("pagevalues", exp_pv)
for k in ["PR-AUC", "ROC-AUC", "F1"]: PV[f"Δ {k}"] = PV[f"{k} (sans)"] - PV[f"{k} (avec)"]
display(PV[["PR-AUC (avec)", "PR-AUC (sans)", "Δ PR-AUC", "ROC-AUC (avec)", "ROC-AUC (sans)", "F1 (avec)", "F1 (sans)", "Rappel (sans)", "Précision (sans)"]].round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=False)
for ax, k in zip(axes, ["PR-AUC", "ROC-AUC", "F1"]):
    x = np.arange(len(PV)); ax.bar(x - .2, PV[f"{k} (avec)"], .4, label="avec PageValues", color=C_NEG); ax.bar(x + .2, PV[f"{k} (sans)"], .4, label="sans PageValues", color=C_POS)
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" (", "\n(") for n in PV.index], fontsize=7, rotation=0); ax.set_title(k); ax.set_ylim(0, 1)
axes[0].legend(fontsize=8)
savefig("17_pagevalues_with_without")

# %% [markdown]
# ### 7.3 Sensibilité au retrait des doublons
# Même protocole sur le fichier **complet** (12 330 sessions, avec les 125 doublons), séparation stratifiée avec la même graine, mêmes hyperparamètres (régression logistique et Random Forest).

# %%
def exp_dup():
    Xf, yf = raw.drop(columns=TARGET), raw[TARGET].values
    Xa, Xb, ya, yb = train_test_split(Xf, yf, test_size=.2, stratify=yf, random_state=SEED)
    key = lambda d: d.astype(str).agg("|".join, axis=1)
    leak = key(Xb).isin(set(key(Xa))).mean()
    rows = []
    for nm in ["Régression logistique", "Random Forest"]:
        est = clone(MODELS[nm]).fit(Xa, ya); sc = get_score(est, Xb); m = all_metrics(yb, sc, (sc >= THR[nm]).astype(int))
        rows.append(dict(modèle=nm, **{"PR-AUC (avec doublons)": m["PR-AUC"], "PR-AUC (sans doublons)": RESULTS[nm]["PR-AUC"], "F1 (avec doublons)": m["F1"], "F1 (sans doublons)": RESULTS[nm]["F1"]}))
    return leak, pd.DataFrame(rows).set_index("modèle")
leak, DUP = cached("dup_sens", exp_dup)
print(f"Part des sessions de test dont une copie exacte figure dans l'entraînement (fichier complet) : {leak:.2%}")
display(DUP.round(3))

# %% [markdown]
# ## 8. Comparaison finale
# ### 8.1 Tableau général (jeu de test) et validation croisée

# %%
T = results_table()
display(style_table(T))

# %%
Tn = T.drop(index=[i for i in T.index if T.loc[i, "Famille"] == "Référence"]).sort_values("PR-AUC (CV)")
fam_col = dict(zip(T["Famille"].unique(), sns.color_palette("deep", len(T["Famille"].unique()))))
fig, ax = plt.subplots(figsize=(9, 0.38 * len(Tn) + 1.2)); y_ = np.arange(len(Tn))
ax.barh(y_ + .2, Tn["PR-AUC (CV)"], .4, color=[fam_col[f] for f in Tn["Famille"]], alpha=.55, label="validation croisée (OOF)")
ax.barh(y_ - .2, Tn["PR-AUC"], .4, color=[fam_col[f] for f in Tn["Famille"]], label="test")
ax.set_yticks(y_); ax.set_yticklabels(Tn.index, fontsize=8); ax.axvline(RESULTS["Dummy (classe majoritaire)"]["PR-AUC"], color="k", ls=":", lw=1)
ax.set_xlabel("PR-AUC"); ax.set_title("PR-AUC par modèle (barres claires : CV ; foncées : test)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=f) for f, c in fam_col.items() if f != "Référence"], fontsize=7, loc="lower right")
savefig("18_models_prauc")

# %% [markdown]
# ### 8.2 Courbes ROC et précision-rappel, matrices de confusion
# Les 6 modèles ayant la meilleure PR-AUC en **validation croisée** (critère non biaisé par le test) sont comparés.

# %%
TOP = list(Tn.sort_values("PR-AUC (CV)", ascending=False).index[:6])
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8)); cols = sns.color_palette("tab10", len(TOP))
for nm, c in zip(TOP, cols):
    fpr, tpr, _ = roc_curve(yte, TEST_SCORE[nm]); axes[0].plot(fpr, tpr, color=c, label=f"{nm} ({RESULTS[nm]['ROC-AUC']:.3f})")
    p, r, _ = precision_recall_curve(yte, TEST_SCORE[nm]); axes[1].plot(r, p, color=c, label=f"{nm} ({RESULTS[nm]['PR-AUC']:.3f})")
axes[0].plot([0, 1], [0, 1], "k:", lw=1); axes[0].set_xlabel("taux de faux positifs"); axes[0].set_ylabel("rappel (TPR)"); axes[0].set_title("Courbes ROC")
axes[1].axhline(yte.mean(), color="k", ls=":", lw=1); axes[1].set_xlabel("rappel"); axes[1].set_ylabel("précision"); axes[1].set_title("Courbes précision-rappel")
for a in axes: a.legend(fontsize=7, loc="lower right" if a is axes[0] else "upper right")
savefig("19_roc_pr_curves")

fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, nm in zip(axes, TOP[:4]):
    cm = confusion_matrix(yte, (TEST_SCORE[nm] >= THR[nm]).astype(int)); cmn = cm / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cmn, annot=np.array([[f"{cm[i, j]}\n({cmn[i, j]:.0%})" for j in range(2)] for i in range(2)]), fmt="", cmap="Blues", cbar=False, ax=ax, vmin=0, vmax=1,
                xticklabels=["prédit\nsans achat", "prédit\nachat"], yticklabels=["réel\nsans achat", "réel\nachat"])
    ax.set_title(nm, fontsize=9)
savefig("20_confusion_matrices")

# %% [markdown]
# ### 8.3 Optimisation du seuil de décision
# Le seuil 0,5 n'est pas optimal avec des classes déséquilibrées. Pour chaque modèle, le seuil maximisant le **F1 sur les scores out-of-fold de l'entraînement** est choisi (le test n'intervient pas), puis appliqué au test.

# %%
def best_threshold(oof, yy):
    p, r, t = precision_recall_curve(yy, oof); f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return t[int(np.argmax(f))]
rows, THR_OPT = [], {}
for nm in Tn.index:
    t = best_threshold(OOF[nm], ytr); THR_OPT[nm] = t; pr = (TEST_SCORE[nm] >= t).astype(int)
    rows.append(dict(modèle=nm, **{"F1 (seuil défaut)": RESULTS[nm]["F1"], "F1 (seuil optimisé)": f1_score(yte, pr),
                                   "Précision": precision_score(yte, pr, zero_division=0), "Rappel": recall_score(yte, pr), "Macro-F1": f1_score(yte, pr, average="macro"),
                                   "Exact. équilibrée": balanced_accuracy_score(yte, pr)}))
THT = pd.DataFrame(rows).set_index("modèle").sort_values("F1 (seuil optimisé)", ascending=False)
display(THT.round(3).style.background_gradient(cmap="Greens", subset=["F1 (seuil optimisé)"]).format("{:.3f}"))

# %% [markdown]
# ### 8.4 Incertitude : intervalles de confiance bootstrap sur le test
# 500 rééchantillonnages du jeu de test (avec remise) pour les 6 meilleurs modèles. Les différences entre modèles voisins sont-elles significatives ?

# %%
def exp_boot(B=500):
    rng = np.random.RandomState(SEED); n = len(yte); idxs = [rng.randint(0, n, n) for _ in range(B)]; out = {}
    for nm in TOP:
        s = TEST_SCORE[nm]; pr = (s >= THR_OPT[nm]).astype(int)
        out[nm] = dict(ap=np.array([average_precision_score(yte[i], s[i]) for i in idxs]), f1=np.array([f1_score(yte[i], pr[i]) for i in idxs]))
    return out
BT = cached("bootstrap", exp_boot)
ci = pd.DataFrame({nm: {"PR-AUC": RESULTS[nm]["PR-AUC"], "IC95 PR-AUC": f"[{np.percentile(v['ap'], 2.5):.3f} ; {np.percentile(v['ap'], 97.5):.3f}]",
                        "F1 (seuil opt.)": THT.loc[nm, "F1 (seuil optimisé)"], "IC95 F1": f"[{np.percentile(v['f1'], 2.5):.3f} ; {np.percentile(v['f1'], 97.5):.3f}]"} for nm, v in BT.items()}).T
display(ci)
fig, ax = plt.subplots(figsize=(8.5, 3.4))
ax.boxplot([BT[n]["ap"] for n in TOP], tick_labels=[n.replace(" (", "\n(") for n in TOP], showfliers=False, patch_artist=True, boxprops=dict(facecolor="#cfe0f3"))
ax.set_ylabel("PR-AUC (bootstrap)"); ax.set_title("Variabilité de la PR-AUC sur le test"); ax.tick_params(axis="x", labelsize=7)
savefig("21_bootstrap_prauc")
d = BT[TOP[0]]["ap"] - BT[TOP[1]]["ap"]
print(f"Différence moyenne de PR-AUC {TOP[0]} − {TOP[1]} = {d.mean():+.3f} ; P(différence > 0) = {(d > 0).mean():.2f}. "
      f"Les intervalles de confiance des meilleurs modèles se chevauchent largement : l'écart est faible au regard de l'incertitude d'échantillonnage.")

# %% [markdown]
# ### 8.5 Coût d'entraînement
# Temps d'ajustement du meilleur réglage sur l'ensemble de l'entraînement (seconde), à confronter à la performance.

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for f, c in fam_col.items():
    d = Tn[Tn["Famille"] == f]
    if len(d): ax.scatter(d["Temps fit (s)"].clip(lower=0.01), d["PR-AUC (CV)"], s=70, color=c, label=f)
for nm, r in Tn.iterrows(): ax.annotate(nm.split(" (")[0], (max(r["Temps fit (s)"], 0.01), r["PR-AUC (CV)"]), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("temps d'entraînement (s, échelle log)"); ax.set_ylabel("PR-AUC (CV)"); ax.legend(fontsize=7); ax.set_title("Performance vs coût de calcul")
savefig("22_time_vs_performance")
display(pd.DataFrame(RESULTS).T.loc[Tn.index, ["Famille", "Temps fit (s)", "Temps réglage+CV (s)"]].sort_values("Temps fit (s)").round(2))

# %% [markdown]
# ## 9. Analyse des erreurs et interprétabilité
# Le modèle retenu pour l'analyse est celui qui a la **meilleure PR-AUC en validation croisée** (choix indépendant du test).

# %%
FINAL = Tn["PR-AUC (CV)"].idxmax(); thr = THR_OPT[FINAL]
print(f"Modèle retenu : {FINAL}  | PR-AUC CV = {Tn.loc[FINAL, 'PR-AUC (CV)']:.3f} | PR-AUC test = {RESULTS[FINAL]['PR-AUC']:.3f} | seuil optimisé = {thr:.3f}")
sc = TEST_SCORE[FINAL]; pr = (sc >= thr).astype(int)
ea = Xte.copy(); ea["y"] = yte; ea["score"] = sc; ea["pred"] = pr
ea["groupe"] = np.select([(ea.y == 1) & (ea.pred == 1), (ea.y == 0) & (ea.pred == 1), (ea.y == 1) & (ea.pred == 0)], ["VP (achat détecté)", "FP (fausse alerte)", "FN (achat manqué)"], "VN (non-achat correct)")
ea["PageValues = 0"] = (ea.PageValues == 0)
ea["Visiteur récurrent"] = (ea.VisitorType == "Returning_Visitor")
prof = ea.groupby("groupe").agg(sessions=("y", "size"), PageValues=("PageValues", "mean"), ExitRates=("ExitRates", "mean"), BounceRates=("BounceRates", "mean"),
                                ProductRelated=("ProductRelated", "mean"), Durée_produits=("ProductRelated_Duration", "mean"), Administrative=("Administrative", "mean"),
                                part_PageValues_nul=("PageValues = 0", "mean"), part_récurrents=("Visiteur récurrent", "mean")).round(3)
display(prof)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for lab, c in [(0, C_NEG), (1, C_POS)]:
    axes[0].hist(sc[yte == lab], bins=40, alpha=.6, color=c, label=["sans achat", "achat"][lab], density=True)
axes[0].axvline(thr, color="k", ls="--", label="seuil"); axes[0].set_yscale("log"); axes[0].set_title("Distribution des scores par classe réelle"); axes[0].legend(fontsize=8)
order = ["VP (achat détecté)", "FN (achat manqué)", "FP (fausse alerte)", "VN (non-achat correct)"]
sns.boxplot(data=ea.assign(lPV=np.log1p(ea.PageValues)), x="groupe", y="lPV", order=order, ax=axes[1], palette="Set2", showfliers=False)
axes[1].set_title("log(1 + PageValues) par groupe"); axes[1].set_xlabel(""); axes[1].tick_params(axis="x", labelsize=7, rotation=15)
em = ea.assign(erreur=(ea.y != ea.pred)).groupby("Month")["erreur"].mean().reindex(order_m).dropna()
em.plot.bar(ax=axes[2], color=C_NEG); axes[2].set_title("Taux d'erreur par mois"); axes[2].set_ylabel("part de sessions mal classées")
savefig("23_error_analysis")

# %%
g = prof.set_index("sessions", append=True).reset_index("sessions").drop(columns="sessions")
fn, fp, tp, tn = [prof.loc[k] for k in ["FN (achat manqué)", "FP (fausse alerte)", "VP (achat détecté)", "VN (non-achat correct)"]]
print(f"• Achats manqués (FN, {int(fn.sessions)}) : {fn.part_PageValues_nul:.0%} ont PageValues = 0 (contre {tp.part_PageValues_nul:.0%} des achats détectés) ; leur navigation est pourtant riche "
      f"({fn.ProductRelated:.0f} pages produits en moyenne vs {tn.ProductRelated:.0f} pour les non-achats bien classés) -> ils ressemblent à des « non-achats » pour le modèle car PageValues domine la décision.")
print(f"• Fausses alertes (FP, {int(fp.sessions)}) : PageValues moyenne = {fp.PageValues:.1f} (contre {tn.PageValues:.1f} pour les VN), {fp.part_récurrents:.0%} de visiteurs récurrents : sessions très engagées, sans transaction (panier abandonné, comparaison de prix...), intrinsèquement incertaines.")
print("• Ces erreurs ne sont donc pas du « bruit aléatoire » : elles se concentrent sur les sessions où la variable dominante (PageValues) est trompeuse ; des variables comportementales plus fines (séquence de clics, contenu du panier) seraient nécessaires pour les réduire.")

# %% [markdown]
# ### 9.1 Importance par permutation (modèle retenu, variables brutes)
# Perte de PR-AUC sur le test lorsque l'on permute aléatoirement une variable brute (5 répétitions) : elle mesure l'apport réel de chaque variable **pour le modèle retenu**, sans biais lié à l'encodage.

# %%
from sklearn.inspection import permutation_importance
def exp_perm():
    r = permutation_importance(MODELS[FINAL], Xte, yte, scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1)
    return pd.DataFrame({"importance": r.importances_mean, "écart-type": r.importances_std}, index=Xte.columns).sort_values("importance", ascending=False)
PI = cached("perm_imp", exp_perm)
fig, ax = plt.subplots(figsize=(7, 4.6)); PI.head(12)[::-1]["importance"].plot.barh(ax=ax, xerr=PI.head(12)[::-1]["écart-type"], color=C_NEG)
ax.set_title(f"Importance par permutation — {FINAL}"); ax.set_xlabel("baisse de PR-AUC")
savefig("24_permutation_importance")

# %% [markdown]
# ### 9.2 Explications SHAP
# SHAP attribue à chaque variable sa contribution (valeur de Shapley) à la prédiction de chaque session. Calculé ici sur la **Random Forest** réglée (explication exacte et rapide pour les arbres) sur 1 000 sessions de test ; il complète l'importance par permutation.

# %%
import shap
def exp_shap():
    pipe = MODELS["Random Forest"]; sub = Xte.sample(1000, random_state=SEED); Zs = pipe.named_steps["prep"].transform(sub)
    sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Zs)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    return sub, Zs, sv
sub, Zs, sv = cached("shap_rf", exp_shap)
plt.figure(figsize=(8, 5.5)); shap.summary_plot(sv, Zs, feature_names=FEATURES, show=False, max_display=14); plt.title("SHAP — Random Forest (effet de chaque variable sur la probabilité d'achat)", fontsize=10)
savefig("25_shap_summary")
plt.figure(figsize=(7, 4.5)); shap.summary_plot(sv, Zs, feature_names=FEATURES, plot_type="bar", show=False, max_display=12); plt.title("SHAP — importance moyenne |valeur|", fontsize=10)
savefig("26_shap_bar")

# %% [markdown]
# **Lecture SHAP.** Une valeur élevée de `PageValues` pousse fortement vers l'achat (jusqu'à +0,4 en probabilité), une valeur nulle vers le non-achat ; un `ExitRates` ou `BounceRates` élevé diminue la probabilité ; les sessions de **novembre** augmentent la probabilité d'achat tandis que **mai** et **mars** la diminuent (saisonnalité commerciale) ; durées et pages produits/administratives ont un effet positif plus modeste.

# %%
# Explication locale : session à achat « manqué » vs session correctement détectée (Random Forest)
pipe_rf = MODELS["Random Forest"]; p_sub = pipe_rf.predict_proba(sub)[:, 1]
ysub = pd.Series(y, index=df.index).loc[sub.index].values
i_tp = int(np.argmax(np.where(ysub == 1, p_sub, -1))); i_fn = int(np.argmin(np.where(ysub == 1, p_sub, 2)))
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, i, t in zip(axes, [i_tp, i_fn], ["Achat bien détecté", "Achat manqué"]):
    s = pd.Series(sv[i], index=FEATURES); s = s.reindex(s.abs().sort_values(ascending=False).index[:8])[::-1]
    ax.barh(s.index, s.values, color=[C_POS if v > 0 else C_NEG for v in s.values]); ax.set_title(f"{t} — proba RF = {p_sub[i]:.2f}"); ax.axvline(0, color="k", lw=.8)
savefig("27_shap_local")
