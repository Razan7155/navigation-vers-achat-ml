# %% [markdown]
# ## 10. Apprentissage non supervisé : profils de navigation
# **Objectif** : regrouper les sessions selon leur comportement de navigation, **sans utiliser `Revenue`** pour former les groupes. La cible n'intervient qu'*après* la constitution des groupes, pour une interprétation externe (taux d'achat par groupe, ARI, NMI).
#
# ### 10.1 Choix des variables, encodage et mise à l'échelle
# Le clustering fondé sur des distances euclidiennes demande des variables numériques comparables :
# * **Variables retenues** : les 8 variables de comportement de navigation — nombre de pages et durée (administratives, informatives, produits), `BounceRates`, `ExitRates`. Transformation $\log(1+x)$ (queues lourdes) puis standardisation.
# * **`PageValues` exclue** de la formation des groupes : elle est construite à partir d'un indicateur lié à la transaction (cf. §1.9) ; l'inclure ferait fuiter indirectement l'information `Revenue` dans les groupes. Une variante *avec* `PageValues` est étudiée en §10.7.
# * **Variables catégorielles** (type de visiteur, mois, week-end…) : non utilisées pour former les groupes (des *one-hot* dans un espace euclidien introduisent des distances artificielles) ; elles servent à **profiler** les groupes a posteriori.
# * Jeu de données : les sessions dédoublonnées (12 205), sans séparation entraînement/test (pas de cible à prédire).

# %%
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cophenet
from scipy.spatial.distance import pdist

CL_FEATS = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
            "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates"]
def cl_matrix(feats):
    d = df[feats].copy()
    for c in feats:
        if c in LOG_COLS: d[c] = np.log1p(d[c])
    return StandardScaler().fit_transform(d)
Zc = cl_matrix(CL_FEATS); yc = df[TARGET].values
pca2 = PCA(n_components=2, random_state=SEED).fit(Zc); P2 = pca2.transform(Zc)
print(f"Matrice de clustering : {Zc.shape} | variance expliquée par les 2 premières composantes (visualisation) : {pca2.explained_variance_ratio_.sum():.1%}")

def hopkins(Z, m=600, seed=SEED):
    """Statistique de Hopkins : ~0,5 = données aléatoires, -> 1 = forte tendance au regroupement."""
    rng = np.random.RandomState(seed); idx = rng.choice(len(Z), m, replace=False); nn = NearestNeighbors(n_neighbors=2).fit(Z)
    u = nn.kneighbors(Z[idx], 2)[0][:, 1]
    U = rng.uniform(Z.min(0), Z.max(0), size=(m, Z.shape[1])); w = nn.kneighbors(U, 1)[0][:, 0]
    return w.sum() / (w.sum() + u.sum())
print(f"Statistique de Hopkins = {hopkins(Zc):.3f} (0,5 = aucune structure ; proche de 1 = structure en groupes)")

# %% [markdown]
# ### 10.2 K-Means
# Minimise l'inertie $\sum_k\sum_{x\in C_k}\|x-\mu_k\|^2$. **Choix de $k$** par quatre critères : coude de l'inertie, **silhouette** (cohésion / séparation, à maximiser), **Davies–Bouldin** (à minimiser), **Calinski–Harabasz** (à maximiser).

# %%
def exp_kmeans_k():
    rows = []
    for k in range(2, 11):
        km = KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit(Zc)
        rows.append(dict(k=k, inertie=km.inertia_, silhouette=silhouette_score(Zc, km.labels_, sample_size=6000, random_state=SEED),
                         davies_bouldin=davies_bouldin_score(Zc, km.labels_), calinski_harabasz=calinski_harabasz_score(Zc, km.labels_),
                         ARI_Revenue=adjusted_rand_score(yc, km.labels_), NMI_Revenue=normalized_mutual_info_score(yc, km.labels_)))
    return pd.DataFrame(rows)
KK = cached("kmeans_k", exp_kmeans_k)
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
for ax, (c, t, good) in zip(axes, [("inertie", "Inertie (coude)", None), ("silhouette", "Silhouette (↑)", "max"), ("davies_bouldin", "Davies–Bouldin (↓)", "min"), ("calinski_harabasz", "Calinski–Harabasz (↑)", "max")]):
    ax.plot(KK["k"], KK[c], marker="o", color=C_NEG); ax.set_title(t); ax.set_xlabel("k")
    if good: kb = KK.loc[KK[c].idxmax() if good == "max" else KK[c].idxmin(), "k"]; ax.axvline(kb, color=C_POS, ls="--", lw=1)
savefig("28_kmeans_choice_k")
display(KK.round(3))

# %% [markdown]
# **Choix de $k$.** Les indices internes sont à comparer entre eux et à l'interprétabilité des groupes ; on privilégie un $k$ qui donne un bon compromis (silhouette élevée, DB bas) tout en restant exploitable commercialement. La valeur retenue est fixée dans la cellule suivante.

# %%
cand = KK[KK["k"].between(3, 8)]
K_FINAL = int(cand.loc[cand["silhouette"].idxmax(), "k"])
print("k retenu (meilleure silhouette parmi k = 3…8, k = 2 écarté car trop grossier pour des « profils ») :", K_FINAL)

# %% [markdown]
# #### Initialisation aléatoire vs K-Means++
# 40 exécutions indépendantes (`n_init=1`) de chaque initialisation : qualité finale (inertie), nombre d'itérations, temps et stabilité (ARI entre chaque solution et la meilleure).

# %%
def exp_init_km(R=40):
    out = {}
    for init in ["random", "k-means++"]:
        runs = []
        for s in range(R):
            t0 = time.time(); km = KMeans(K_FINAL, init=init, n_init=1, random_state=s).fit(Zc); runs.append((km.inertia_, km.n_iter_, time.time() - t0, km.labels_))
        out[init] = runs
    best = min((r for v in out.values() for r in v), key=lambda r: r[0])[3]
    return {init: pd.DataFrame([dict(inertie=r[0], itérations=r[1], temps=r[2], ARI_vs_meilleure=adjusted_rand_score(best, r[3])) for r in v]) for init, v in out.items()}
KI = cached("kmeans_init", exp_init_km)
summ = pd.DataFrame({i: {"inertie moyenne": d["inertie"].mean(), "inertie min": d["inertie"].min(), "inertie max": d["inertie"].max(), "itérations moyennes": d["itérations"].mean(),
                         "temps moyen (s)": d["temps"].mean(), "ARI moyen vs meilleure": d["ARI_vs_meilleure"].mean(), "part ARI > 0,95": (d["ARI_vs_meilleure"] > .95).mean()} for i, d in KI.items()}).T
display(summ.round(4))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, c, t in zip(axes, ["inertie", "itérations", "ARI_vs_meilleure"], ["Inertie finale", "Itérations jusqu'à convergence", "Stabilité (ARI vs meilleure solution)"]):
    ax.boxplot([KI["random"][c], KI["k-means++"][c]], tick_labels=["aléatoire", "K-Means++"], patch_artist=True, boxprops=dict(facecolor="#cfe0f3")); ax.set_title(t, fontsize=10)
savefig("29_kmeans_init")

# %% [markdown]
# ### 10.3 Clustering hiérarchique agglomératif
# Coût en $O(n^2)$ mémoire : un **échantillon aléatoire de 3 000 sessions** est utilisé (représentatif : la distribution des variables et la part d'achats sont vérifiées ci-dessous). Comparaison de 4 critères d'agrégation (*linkage*) par la **corrélation cophénétique** (fidélité du dendrogramme aux distances d'origine) et la silhouette.

# %%
rs = np.random.RandomState(SEED); samp = np.sort(rs.choice(len(Zc), 3000, replace=False)); Zs_ = Zc[samp]
print(f"Échantillon : part d'achats = {yc[samp].mean():.3f} (population : {yc.mean():.3f}) ; test de Kolmogorov–Smirnov sur ProductRelated_Duration : p = {stats.ks_2samp(df['ProductRelated_Duration'].values[samp], df['ProductRelated_Duration'].values).pvalue:.2f}")
def exp_hier():
    d = pdist(Zs_); out = {}
    for meth in ["ward", "complete", "average", "single"]:
        L = linkage(Zs_ if meth == "ward" else d, method=meth); cc = cophenet(L, d)[0]
        lab = fcluster(L, K_FINAL, "maxclust"); sil = silhouette_score(Zs_, lab) if len(set(lab)) > 1 else np.nan
        out[meth] = dict(L=L, cophenetic=cc, silhouette=sil, tailles=np.bincount(lab)[1:].tolist(), DB=davies_bouldin_score(Zs_, lab) if len(set(lab)) > 1 else np.nan)
    return out
HC = cached("hier", exp_hier)
display(pd.DataFrame({m: {k: v[k] for k in ["cophenetic", "silhouette", "DB", "tailles"]} for m, v in HC.items()}).T)
fig, ax = plt.subplots(figsize=(11, 3.8))
dendrogram(HC["ward"]["L"], truncate_mode="lastp", p=30, ax=ax, color_threshold=HC["ward"]["L"][-(K_FINAL - 1), 2], no_labels=True)
ax.set_title(f"Dendrogramme (Ward, 30 derniers regroupements, coupure à k = {K_FINAL})"); ax.set_ylabel("distance de fusion")
savefig("30_dendrogram")

# %% [markdown]
# ### 10.4 DBSCAN
# Regroupement par densité : un point est *central* s'il a au moins `minPts` voisins à distance $\le\varepsilon$ ; les groupes sont les composantes connexes de points centraux, les points isolés sont du **bruit**. $\varepsilon$ est choisi avec le graphe des distances au $k$-ième voisin ($k=$ `minPts`) puis par une grille.

# %%
MINPTS_REF = 2 * Zc.shape[1]                                              # règle usuelle : minPts ≈ 2·dimension
kd = np.sort(NearestNeighbors(n_neighbors=MINPTS_REF).fit(Zc).kneighbors(Zc)[0][:, -1])
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.plot(kd, color=C_NEG); ax.set_title(f"Distance au {MINPTS_REF}-ième voisin (triée)"); ax.set_xlabel("sessions triées"); ax.set_ylabel("distance"); ax.set_ylim(0, np.percentile(kd, 99.8))
savefig("31_dbscan_kdistance")

def exp_dbscan():
    rows = []
    for mp in [10, MINPTS_REF, 30]:
        for eps in [0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2]:
            lab = DBSCAN(eps=eps, min_samples=mp).fit_predict(Zc); core = lab >= 0; ncl = len(set(lab[core]))
            ok = ncl >= 2 and core.sum() > 100
            rows.append(dict(minPts=mp, eps=eps, groupes=ncl, bruit_pct=100 * (~core).mean(), plus_gros_pct=100 * (np.bincount(lab[core]).max() / len(lab)) if core.any() else 0,
                             silhouette=silhouette_score(Zc[core], lab[core], sample_size=min(5000, core.sum()), random_state=SEED) if ok else np.nan,
                             DB=davies_bouldin_score(Zc[core], lab[core]) if ok else np.nan))
    return pd.DataFrame(rows)
DB_ = cached("dbscan_grid", exp_dbscan)
display(DB_.round(3))

# %% [markdown]
# Le critère de sélection de DBSCAN combine : un nombre de groupes ≥ 2, un taux de bruit raisonnable (< 15 %) et une silhouette (hors bruit) élevée. Les données de navigation forment un **continuum dense** avec une longue traîne de sessions atypiques : DBSCAN isole facilement un grand noyau et du bruit, mais subdivise difficilement ce noyau — limite discutée en §10.5.

# %%
okc = DB_[(DB_["groupes"] >= 2) & (DB_["bruit_pct"] < 15)]
sel = (okc if len(okc) else DB_[DB_["groupes"] >= 2]).sort_values("silhouette", ascending=False).iloc[0]
EPS, MP = float(sel["eps"]), int(sel["minPts"])
lab_db = DBSCAN(eps=EPS, min_samples=MP).fit_predict(Zc)
print(f"DBSCAN retenu : eps = {EPS}, minPts = {MP} -> {len(set(lab_db[lab_db >= 0]))} groupes, bruit = {(lab_db < 0).mean():.1%}, tailles = {np.bincount(lab_db[lab_db >= 0]).tolist()}")

# %% [markdown]
# ### 10.5 Comparaison des trois méthodes
# Mesures **internes** (silhouette, Davies–Bouldin, Calinski–Harabasz) et mesures **externes** (ARI, NMI par rapport à `Revenue`, calculées *uniquement après* l'apprentissage ; pour DBSCAN, le bruit forme un groupe à part).

# %%
km_final = KMeans(K_FINAL, init="k-means++", n_init=20, random_state=SEED).fit(Zc); lab_km = km_final.labels_
# Numérotation des groupes par engagement croissant (durée moyenne sur les pages produits) pour des étiquettes stables
_ord = np.argsort(df.groupby(lab_km)["ProductRelated_Duration"].mean().values); lab_km = np.argsort(_ord)[lab_km]
lab_hc = np.full(len(Zc), -1); L = HC["ward"]["L"]; lab_hc_s = fcluster(L, K_FINAL, "maxclust") - 1

def internal(Z, lab, mask=None):
    m = np.ones(len(lab), bool) if mask is None else mask
    if len(set(lab[m])) < 2: return [np.nan] * 3
    return [silhouette_score(Z[m], lab[m], sample_size=min(5000, m.sum()), random_state=SEED), davies_bouldin_score(Z[m], lab[m]), calinski_harabasz_score(Z[m], lab[m])]
rows = [("K-Means (k-means++)", len(set(lab_km)), 0.0, *internal(Zc, lab_km), adjusted_rand_score(yc, lab_km), normalized_mutual_info_score(yc, lab_km), len(Zc)),
        ("Hiérarchique (Ward, échantillon)", K_FINAL, 0.0, *internal(Zs_, lab_hc_s), adjusted_rand_score(yc[samp], lab_hc_s), normalized_mutual_info_score(yc[samp], lab_hc_s), len(samp)),
        ("DBSCAN (hors bruit)", len(set(lab_db[lab_db >= 0])), 100 * (lab_db < 0).mean(), *internal(Zc, lab_db, lab_db >= 0), adjusted_rand_score(yc, lab_db), normalized_mutual_info_score(yc, lab_db), len(Zc))]
CMP = pd.DataFrame(rows, columns=["méthode", "groupes", "bruit (%)", "silhouette", "Davies-Bouldin", "Calinski-Harabasz", "ARI (Revenue)", "NMI (Revenue)", "sessions évaluées"]).set_index("méthode")
display(CMP.round(3))
print("ARI entre K-Means et hiérarchique (sur l'échantillon) :", round(adjusted_rand_score(lab_km[samp], lab_hc_s), 3))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2)); pal = sns.color_palette("tab10", 12)
for ax, lab, t, Pp in [(axes[0], lab_km, f"K-Means (k={K_FINAL})", P2), (axes[1], lab_hc_s, f"Hiérarchique Ward (échantillon, k={K_FINAL})", P2[samp]), (axes[2], lab_db, "DBSCAN (gris = bruit)", P2)]:
    for g in sorted(set(lab)):
        mk_ = lab == g; ax.scatter(Pp[mk_, 0], Pp[mk_, 1], s=4, alpha=.5, color="lightgray" if g < 0 else pal[g % 10], label=("bruit" if g < 0 else f"G{g}"))
    ax.set_title(t, fontsize=10); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
axes[0].legend(markerscale=3, fontsize=7, ncol=2)
savefig("32_clustering_comparison")

# %% [markdown]
# ### 10.6 Profils des groupes K-Means
# Description des groupes **sur l'échelle d'origine** (moyennes) et lien avec l'achat (interprétation externe uniquement).

# %%
prof_df = df.assign(groupe=lab_km)
prof_df["Récurrent"] = (prof_df.VisitorType == "Returning_Visitor").astype(int); prof_df["Nouveau"] = (prof_df.VisitorType == "New_Visitor").astype(int)
CP = prof_df.groupby("groupe").agg(sessions=("groupe", "size"), pages_produits=("ProductRelated", "mean"), durée_produits_s=("ProductRelated_Duration", "mean"),
                                   pages_admin=("Administrative", "mean"), pages_info=("Informational", "mean"), BounceRates=("BounceRates", "mean"), ExitRates=("ExitRates", "mean"),
                                   PageValues=("PageValues", "mean"), part_récurrents=("Récurrent", "mean"), part_nouveaux=("Nouveau", "mean"), week_end=("Weekend", "mean"),
                                   taux_achat=("Revenue", "mean"))
CP["part_sessions"] = CP["sessions"] / len(df); CP["part_des_achats"] = prof_df.groupby("groupe")["Revenue"].sum() / prof_df["Revenue"].sum()
display(CP.round(3))

z = pd.DataFrame(Zc, columns=CL_FEATS).assign(groupe=lab_km).groupby("groupe").mean()
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
sns.heatmap(z.T, annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=axes[0], cbar_kws={"label": "écart à la moyenne (écarts-types)"}, annot_kws={"size": 8})
axes[0].set_title("Profil standardisé des groupes (variables de formation)"); axes[0].set_xlabel("groupe")
axes[1].bar([f"G{g}" for g in CP.index], CP["taux_achat"] * 100, color=sns.color_palette("tab10", len(CP))); axes[1].axhline(yc.mean() * 100, color="k", ls="--", lw=1, label="moyenne globale")
for i, (g, r) in enumerate(CP.iterrows()): axes[1].text(i, r["taux_achat"] * 100 + .5, f"{r['taux_achat']:.1%}", ha="center", fontsize=8)
axes[1].set_title("Taux d'achat par groupe (interprétation externe)"); axes[1].set_ylabel("%"); axes[1].legend(fontsize=8)
savefig("33_cluster_profiles")

GROUP_NAMES = {0: "Visiteurs de passage", 1: "Navigateurs standards", 2: "Explorateurs engagés"} if K_FINAL == 3 else {g: f"Groupe {g}" for g in range(K_FINAL)}
print({f"G{g}": n for g, n in GROUP_NAMES.items()})
# Différences significatives de taux d'achat entre groupes (khi-deux)
chi2, p, *_ = stats.chi2_contingency(pd.crosstab(lab_km, yc)); print(f"Test du khi-deux (groupe × Revenue) : khi² = {chi2:.1f}, p = {p:.2e}")

# %% [markdown]
# **Interprétation des trois profils** (K-Means, $k=3$ ; chiffres du tableau ci-dessus) :
# * **G0 — Visiteurs de passage** (~7 % des sessions) : 2 à 3 pages produits en moyenne, durée quasi nulle, taux de rebond et de sortie très élevés (~17–18 %), **aucun PageValues** ; ils n'achètent pratiquement jamais (taux d'achat ≈ 0,5 %).
# * **G1 — Navigateurs standards** (~74 %) : une trentaine de pages produits, navigation normale, taux d'achat voisin de la moyenne (~15 %) ; c'est le gros du trafic et des achats.
# * **G2 — Explorateurs engagés** (~19 %) : plus de 60 pages produits, durées de plusieurs dizaines de minutes, pages informatives et administratives consultées ; leur taux d'achat est le plus élevé (~24 %) et ils réalisent ~29 % des achats.
#
# Les groupes ont été formés **sans** `Revenue` mais **diffèrent nettement par le taux d'achat** (test du khi-deux très significatif). Cependant l'**ARI et le NMI avec `Revenue` sont proches de zéro** : le découpage en profils de navigation ne reproduit pas la partition achat / non-achat, qui dépend surtout de `PageValues` (non utilisée ici). Les deux tâches sont donc **complémentaires** : le clustering décrit *comment* on navigue, la classification prédit *si* l'on achète.

# %% [markdown]
# ### 10.7 Sensibilité : variante avec `PageValues`, et stabilité
# (a) K-Means avec `PageValues` dans les variables de formation ; (b) stabilité du partitionnement K-Means par rééchantillonnage (20 sous-échantillons à 80 % : ARI moyen entre le partitionnement de référence et celui obtenu en réaffectant).

# %%
Zpv = cl_matrix(CL_FEATS + ["PageValues"])
km_pv = KMeans(K_FINAL, init="k-means++", n_init=10, random_state=SEED).fit(Zpv)
def stab(Z, k, R=20):
    ref = KMeans(k, n_init=10, random_state=SEED).fit(Z); r = np.random.RandomState(SEED); a = []
    for _ in range(R):
        idx = r.choice(len(Z), int(.8 * len(Z)), replace=False); m = KMeans(k, n_init=5, random_state=int(r.randint(1e6))).fit(Z[idx]); a.append(adjusted_rand_score(ref.predict(Z[idx]), m.labels_))
    return np.mean(a), np.std(a)
sens = pd.DataFrame({"sans PageValues (retenu)": [*internal(Zc, lab_km), adjusted_rand_score(yc, lab_km), normalized_mutual_info_score(yc, lab_km), *stab(Zc, K_FINAL)],
                     "avec PageValues": [*internal(Zpv, km_pv.labels_), adjusted_rand_score(yc, km_pv.labels_), normalized_mutual_info_score(yc, km_pv.labels_), *stab(Zpv, K_FINAL)]},
                    index=["silhouette", "Davies-Bouldin", "Calinski-Harabasz", "ARI (Revenue)", "NMI (Revenue)", "stabilité : ARI moyen", "stabilité : écart-type"]).T
display(sens.round(3))
