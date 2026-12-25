# %% [markdown]
# ## 3. Classification supervisée
# ### 3.1 Modèles linéaires
# * **Régression logistique** : $P(y=1\mid x)=\sigma(w^\top x+b)$, apprise en minimisant l'entropie croisée pondérée + pénalité $\ell_2$ (hyperparamètre $C=1/\lambda$).
# * **Classificateur linéaire par régression des moindres carrés** (comparaison pédagogique) : on régresse la cible $y\in\{0,1\}$ par MCO, $\hat f(x)=w^\top x+b$, puis on classe par $\hat f(x)\ge 0{,}5$. Ce modèle n'est pas fait pour la classification (scores hors de $[0,1]$, sensibilité au déséquilibre), ce que les résultats illustreront.

# %%
from sklearn.linear_model import LogisticRegression, LinearRegression

class LeastSquaresClassifier(BaseEstimator, ClassifierMixin):
    """Classificateur par régression linéaire (MCO) sur la cible {0,1} ; décision à 0,5."""
    def __init__(self, balanced=True): self.balanced = balanced
    def fit(self, X, y):
        sw = None
        if self.balanced:
            w = len(y) / (2 * np.bincount(y)); sw = w[y]
        self.reg_ = LinearRegression().fit(X, y, sample_weight=sw); self.classes_ = np.array([0, 1]); return self
    def decision_function(self, X): return self.reg_.predict(X) - 0.5
    def predict(self, X): return (self.decision_function(X) >= 0).astype(int)

fit_eval("logreg", "Régression logistique", "Linéaire",
         mk(LogisticRegression(class_weight="balanced", max_iter=2000)),
         grid={"clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]})
fit_eval("lsq", "Moindres carrés (linéaire)", "Linéaire", mk(LeastSquaresClassifier(balanced=True)))
fit_eval("lsq_nb", "Moindres carrés (sans pondération)", "Linéaire", mk(LeastSquaresClassifier(balanced=False)))
style_table(results_table(["Linéaire"]))

# %% [markdown]
# **Lecture.** Les deux approches linéaires classent les sessions de manière comparable (PR-AUC voisines) : la différence tient surtout au **compromis précision / rappel** au seuil par défaut. La pondération des classes déplace la décision vers un rappel élevé (au prix de la précision), alors que les moindres carrés sans pondération restent prudents. Le modèle par régression produit en outre des scores hors de $[0,1]$ (pas de probabilité), ce qui motive la régression logistique pour la classification.

# %% [markdown]
# ### 3.2 Classificateurs de base
# #### Arbre de décision
# Arbre CART (critère de Gini) ; l'élagage et la profondeur contrôlent le sur-apprentissage.

# %%
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
fit_eval("tree", "Arbre de décision", "Base",
         mk(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
         grid={"clf__max_depth": [3, 4, 5, 6, 8], "clf__min_samples_leaf": [10, 30, 60], "clf__ccp_alpha": [0, 0.0005, 0.002]})

tree_pipe = MODELS["Arbre de décision"]
fig, ax = plt.subplots(figsize=(15, 6.5))
plot_tree(tree_pipe.named_steps["clf"], feature_names=FEATURES, class_names=["Sans achat", "Achat"], filled=True, rounded=True,
          max_depth=3, fontsize=8, ax=ax, impurity=False, proportion=True)
ax.set_title("Arbre de décision retenu (3 premiers niveaux)")
savefig("06_decision_tree")

# %% [markdown]
# #### Méthodes à règles : OneR et RIPPER
# * **OneR** (Holte, 1993) : retient **une seule variable** (numérique discrétisée en déciles) dont les règles « modalité → classe majoritaire » font le moins d'erreurs. Implémentation personnelle, avec score = proportion d'achats dans la modalité.
# * **RIPPER** (Cohen, 1995) : apprentissage d'un ensemble de règles « si … alors achat », par la bibliothèque `wittgenstein`. Appliqué aux variables numériques de comportement (les règles sur variables catégorielles sont peu lisibles) ; sa première étape est une discrétisation interne.

# %%
class OneRClassifier(BaseEstimator, ClassifierMixin):
    """OneR : la meilleure règle à une variable (numériques discrétisées par quantiles, catégorielles telles quelles)."""
    def __init__(self, n_bins=10, balanced=True): self.n_bins, self.balanced = n_bins, balanced
    def _bin(self, col, s):
        if col in self.edges_: return np.digitize(s.values, self.edges_[col])
        return s.astype(str).values
    def fit(self, X, y):
        self.classes_ = np.array([0, 1]); self.edges_, self.rules_ = {}, {}
        w = (len(y) / (2 * np.bincount(y)))[y] if self.balanced else np.ones(len(y))
        best = (np.inf, None); self.prior_ = np.average(y, weights=w)
        for c in X.columns:
            if c in NUM:
                e = np.unique(np.quantile(X[c], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
                self.edges_[c] = e
            b = self._bin(c, X[c]); g = pd.DataFrame({"b": b, "y": y, "w": w})
            agg = g.groupby("b").apply(lambda d: pd.Series({"pos": (d.w * d.y).sum(), "tot": d.w.sum()}))
            rate = (agg.pos / agg.tot)
            err = (np.minimum(agg.pos, agg.tot - agg.pos)).sum()          # erreur pondérée de la règle
            self.rules_[c] = rate.to_dict()
            if err < best[0]: best = (err, c)
        self.best_var_ = best[1]; return self
    def predict_proba(self, X):
        b = self._bin(self.best_var_, X[self.best_var_]); r = self.rules_[self.best_var_]
        p = np.array([r.get(v, self.prior_) for v in b]); return np.c_[1 - p, p]
    def predict(self, X): return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
    def describe(self):
        """Règle lisible : intervalle de la variable -> score (proportion pondérée d'achats)."""
        r = self.rules_[self.best_var_]; e = self.edges_.get(self.best_var_)
        out = []
        for k, v in sorted(r.items(), key=lambda kv: str(kv[0])):
            if e is None: lab = f"{self.best_var_} = {k}"
            else:
                lo = "-inf" if k == 0 else f"{e[k-1]:g}"; hi = "+inf" if k >= len(e) else f"{e[k]:g}"
                lab = f"{lo} <= {self.best_var_} < {hi}"
            out.append(f"   {lab:<42s} -> score d'achat {v:.3f}  => {'ACHAT' if v >= .5 else 'pas d achat'}")
        return "\n".join(out)

o = fit_eval("oner", "OneR", "Base", OneRClassifier(n_bins=10, balanced=True))
print("Variable retenue par OneR :", MODELS["OneR"].best_var_)
print(MODELS["OneR"].describe())

# %%
import wittgenstein as lw
RIP_COLS = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
            "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues"]

class RipperClassifier(BaseEstimator, ClassifierMixin):
    """Enveloppe sklearn de RIPPER (wittgenstein) sur les variables numériques de comportement."""
    def __init__(self, k=2, prune_size=0.33, max_rules=12, random_state=SEED):
        self.k, self.prune_size, self.max_rules, self.random_state = k, prune_size, max_rules, random_state
    def fit(self, X, y):
        d = X[RIP_COLS].copy(); d["Revenue"] = y
        self.rip_ = lw.RIPPER(k=self.k, prune_size=self.prune_size, max_rules=self.max_rules, random_state=self.random_state, verbosity=0)
        self.rip_.fit(d, class_feat="Revenue", pos_class=1); self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X): return self.rip_.predict_proba(X[RIP_COLS])
    def predict(self, X): return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

fit_eval("ripper", "RIPPER", "Base", RipperClassifier(), grid={"max_rules": [4, 8, 12], "prune_size": [0.25, 0.4]})
print("\nJeu de règles RIPPER (« si … alors achat ») :")
for r in MODELS["RIPPER"].rip_.ruleset_.rules[:6]: print("  •", r)

# %% [markdown]
# **Remarque.** Les règles de RIPPER s'appuient presque toutes sur `PageValues` : la prédiction d'achat est dominée par cette variable (voir §7).

# %% [markdown]
# #### K plus proches voisins (KNN)
# Classement par vote des $k$ sessions les plus proches (distance euclidienne sur les variables prétraitées). Pas de pondération des classes disponible : on s'appuie sur la pondération par distance et sur le seuil (§8).

# %%
from sklearn.neighbors import KNeighborsClassifier
fit_eval("knn", "KNN", "Base", mk(KNeighborsClassifier()),
         grid={"clf__n_neighbors": [5, 11, 21, 41, 81], "clf__weights": ["uniform", "distance"]})

# %% [markdown]
# #### Naïve Bayes
# Hypothèse d'indépendance conditionnelle des variables sachant la classe : $P(y\mid x)\propto P(y)\prod_j P(x_j\mid y)$. Version gaussienne sur la matrice prétraitée (les variables *one-hot* ne sont pas gaussiennes : limite du modèle, discutée dans les résultats). Le réglage porte sur `var_smoothing` ; la correction du déséquilibre passe par le seuil.

# %%
from sklearn.naive_bayes import GaussianNB
fit_eval("nb", "Naïve Bayes (gaussien)", "Base", mk(GaussianNB()),
         grid={"clf__var_smoothing": [1e-9, 1e-6, 1e-4, 1e-2, 1e-1, 1.0]})

# %% [markdown]
# #### Réseau bayésien (sous-ensemble de variables)
# Un réseau bayésien est un graphe orienté acyclique encodant la factorisation $P(X_1,\dots,X_m)=\prod_i P(X_i\mid \mathrm{Pa}(X_i))$. Il exige des variables **discrètes** : on retient un sous-ensemble adapté — `PageValues`, `ExitRates`, `BounceRates`, `ProductRelated_Duration`, `Administrative`, `VisitorType`, `Month` (regroupé en trimestres), `Weekend` — discrétisé en 3-4 classes par quantiles. La **structure** est apprise par escalade (*Hill Climbing*, score BIC, au plus 3 parents), les **paramètres** par estimation bayésienne (a priori de Dirichlet/BDeu). La prédiction est $P(\text{Revenue}=1\mid \text{preuves})$ par inférence exacte.

# %%
from pgmpy.estimators import HillClimbSearch
from pgmpy.parameter_estimator import DiscreteBayesianEstimator
try:
    from pgmpy.models import DiscreteBayesianNetwork as BNModel
except ImportError:
    from pgmpy.models import BayesianNetwork as BNModel
from pgmpy.inference import VariableElimination

BN_NUM = {"PageValues": [0, 0.01, 10], "ExitRates": 4, "BounceRates": 3, "ProductRelated_Duration": 4, "Administrative": [0, 1, 3]}
Q = {"Feb": "T1", "Mar": "T1", "May": "T2", "June": "T2", "Jul": "T3", "Aug": "T3", "Sep": "T3", "Oct": "T4", "Nov": "T4", "Dec": "T4"}

class BayesNetClassifier(BaseEstimator, ClassifierMixin):
    """Réseau bayésien discret (structure par Hill Climbing/BIC) pour prédire Revenue."""
    def __init__(self, max_indegree=3, prior_weight=5): self.max_indegree, self.prior_weight = max_indegree, prior_weight
    def _discretize(self, X, fit=False):
        D = pd.DataFrame(index=X.index)
        if fit: self.cuts_ = {}
        for c, spec in BN_NUM.items():
            if fit:
                if isinstance(spec, list): cuts = np.array(spec, float)
                else: cuts = np.unique(np.quantile(X[c], np.linspace(0, 1, spec + 1)[1:-1]))
                self.cuts_[c] = cuts
            D[c] = np.digitize(X[c].values, self.cuts_[c]).astype(str)
        D["VisitorType"] = X["VisitorType"].values; D["Month"] = X["Month"].map(Q).values; D["Weekend"] = X["Weekend"].astype(str).values
        return D
    def fit(self, X, y):
        D = self._discretize(X, fit=True); D["Revenue"] = np.asarray(y).astype(str)
        dag = HillClimbSearch(D).estimate(scoring_method="bic-d", max_indegree=self.max_indegree, show_progress=False)
        self.model_ = BNModel(dag.edges()); self.model_.add_nodes_from(D.columns)
        self.model_.fit(D, estimator=DiscreteBayesianEstimator(prior_type="BDeu", equivalent_sample_size=self.prior_weight))
        self.edges_ = list(self.model_.edges()); self.classes_ = np.array([0, 1]); self.cols_ = [c for c in D.columns if c != "Revenue"]
        # Pour la vitesse : table de probabilités pour chaque combinaison observée des variables du manteau de Markov
        self.infer_ = VariableElimination(self.model_); self._cache = {}
        mb = set(self.model_.get_markov_blanket("Revenue")); self.mb_ = [c for c in self.cols_ if c in mb]
        return self
    def predict_proba(self, X):
        D = self._discretize(X); p = np.empty(len(D))
        for i, row in enumerate(D[self.mb_].itertuples(index=False, name=None)):
            if row not in self._cache:
                try:
                    q = self.infer_.query(["Revenue"], evidence=dict(zip(self.mb_, row)), show_progress=False)
                    self._cache[row] = float(q.values[list(q.state_names["Revenue"]).index("1")])
                except Exception:                      # modalité jamais vue à l'apprentissage -> a priori
                    self._cache[row] = float(self.model_.get_cpds("Revenue").values.ravel()[-1]) if not self.mb_ else 0.155
            p[i] = self._cache[row]
        return np.c_[1 - p, p]
    def predict(self, X): return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

o = fit_eval("bayesnet", "Réseau bayésien", "Base", BayesNetClassifier(), grid={"max_indegree": [2, 3], "prior_weight": [1, 10]})
bn = MODELS["Réseau bayésien"]
print("Variables dans le manteau de Markov de Revenue :", bn.mb_)
print("Arêtes apprises :", bn.edges_)

# %% [markdown]
# ### 3.3 SVM et méthodes à noyau
# Le SVM maximise la marge $2/\|w\|$ ; en version à marge souple : $\min_{w,b}\frac12\|w\|^2+C\sum_i \xi_i$ avec pondération des classes. Le **kernel trick** remplace le produit scalaire $\langle\varphi(x),\varphi(x')\rangle$ par un noyau $K(x,x')$ calculé sans construire explicitement $\varphi$ :
# * linéaire $K=\langle x,x'\rangle$ ; polynomial $K=(\gamma\langle x,x'\rangle+r)^d$ ; **RBF** $K=\exp(-\gamma\|x-x'\|^2)$ (carte de caractéristiques de dimension infinie).
#
# #### Étude des cartes de caractéristiques (*feature maps*) et du kernel trick
# 1. Sur un jeu de données jouet non linéairement séparable (cercles concentriques), un SVM linéaire échoue ; une **carte de caractéristiques explicite** (polynomiale de degré 2) le rend linéairement séparable ; les noyaux polynomial et RBF y parviennent *sans* calculer la carte.
# 2. Vérification numérique : pour $\varphi(x)=(1,\sqrt2x_1,\dots,\sqrt2x_d,x_1^2,\dots,x_d^2,\sqrt2x_ix_j)_{i<j}$ on a exactement $\langle\varphi(x),\varphi(x')\rangle=(1+\langle x,x'\rangle)^2$.

# %%
from sklearn.svm import SVC, LinearSVC
from sklearn.datasets import make_circles
from sklearn.preprocessing import PolynomialFeatures

def phi2(Z):
    """Carte de caractéristiques polynomiale de degré 2 telle que <phi(x),phi(x')> = (1 + <x,x'>)^2."""
    n, d = Z.shape; cols = [np.ones(n)] + [np.sqrt(2) * Z[:, i] for i in range(d)] + [Z[:, i] ** 2 for i in range(d)]
    cols += [np.sqrt(2) * Z[:, i] * Z[:, j] for i in range(d) for j in range(i + 1, d)]
    return np.column_stack(cols)

rng = np.random.RandomState(0); A = rng.randn(6, 4); B = rng.randn(5, 4)
K_trick = (1 + A @ B.T) ** 2; K_map = phi2(A) @ phi2(B).T
print(f"Écart maximal entre (1+<x,x'>)² et <φ(x),φ(x')> : {np.abs(K_trick - K_map).max():.2e}  (dimension de φ : {phi2(A).shape[1]} pour d = 4)")

Z, zy = make_circles(n_samples=500, factor=0.4, noise=0.12, random_state=1)
models_toy = {"SVM linéaire\n(espace d'origine)": SVC(kernel="linear", C=1),
              "Carte explicite φ (deg. 2)\n+ SVM linéaire": Pipeline([("phi", FunctionTransformer(phi2)), ("svm", SVC(kernel="linear", C=1))]),
              "Noyau polynomial (deg. 2)\n(kernel trick)": SVC(kernel="poly", degree=2, gamma=1, coef0=1, C=1),
              "Noyau RBF\n(kernel trick)": SVC(kernel="rbf", gamma=2, C=1)}
gx, gy = np.meshgrid(np.linspace(-1.7, 1.7, 220), np.linspace(-1.7, 1.7, 220))
fig, axes = plt.subplots(1, 4, figsize=(16, 3.7))
for ax, (t, m) in zip(axes, models_toy.items()):
    m.fit(Z, zy); P = m.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.contourf(gx, gy, P, alpha=.25, cmap="coolwarm"); ax.scatter(*Z.T, c=zy, cmap="coolwarm", s=10, edgecolor="none")
    ax.set_title(f"{t}\nprécision = {m.score(Z, zy):.2f}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
savefig("07_kernel_trick_toy")

# %% [markdown]
# #### SVM sur les données e-commerce : linéaire, polynomial, RBF
# Les SVM utilisent `class_weight="balanced"` ; le score est la fonction de décision (seuil 0). Le SVM à noyau a un coût d'apprentissage d'ordre $O(n^2)$ à $O(n^3)$ : le réglage est donc limité à une recherche aléatoire.

# %%
fit_eval("svm_lin", "SVM linéaire", "SVM / noyaux", mk(LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED)),
         grid={"clf__C": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]})
fit_eval("svm_poly", "SVM polynomial", "SVM / noyaux", mk(SVC(kernel="poly", class_weight="balanced", coef0=1, gamma="scale", cache_size=500)),
         grid={"clf__degree": [2, 3], "clf__C": [0.1, 1]})

# %%
from scipy.stats import loguniform
fit_eval("svm_rbf", "SVM RBF", "SVM / noyaux", mk(SVC(kernel="rbf", class_weight="balanced", cache_size=500)),
         grid={"clf__C": loguniform(0.3, 30), "clf__gamma": loguniform(1e-3, 3e-2)}, n_iter=7)

# %% [markdown]
# #### Approximation explicite du noyau RBF (*random features* / Nyström)
# Pour passer à l'échelle, on peut approcher le noyau par une carte de caractéristiques explicite de dimension finie $\tilde\varphi$ et entraîner un **SVM linéaire** (rapide) : $K(x,x')\approx\langle\tilde\varphi(x),\tilde\varphi(x')\rangle$. Comparaison avec le SVM RBF exact (qualité et temps).

# %%
from sklearn.kernel_approximation import Nystroem
g_best = PARAMS["SVM RBF"]["clf__gamma"]
fit_eval("svm_nys", "SVM linéaire + carte Nyström (RBF)", "SVM / noyaux",
         Pipeline([("prep", make_prep()), ("nys", Nystroem(gamma=g_best, n_components=300, random_state=SEED)),
                          ("clf", LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED))]),
         grid={"clf__C": [0.1, 1, 10]})
style_table(results_table(["SVM / noyaux"]))

# %% [markdown]
# **Lecture.** Les trois noyaux donnent des performances proches (PR-AUC test entre 0,71 et 0,73 pour les noyaux non linéaires, contre 0,68 pour le SVM linéaire) : le gain apporté par la non-linéarité est réel mais modeste. L'approximation de Nyström (carte de caractéristiques explicite + SVM linéaire) atteint une qualité au moins équivalente au RBF exact, avec un temps d'apprentissage environ deux fois plus faible ici — avantage qui croît avec la taille des données.

# %%
style_table(results_table(["Linéaire", "Base", "SVM / noyaux", "Référence"]))
