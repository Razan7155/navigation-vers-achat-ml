# %% [markdown]
# ## 4. Réseaux de neurones
# Cette section étudie les réseaux de neurones de façon approfondie. Pour **maîtriser et observer** chaque mécanisme demandé (rétropropagation, biais, initialisations Xavier/Glorot et He, taux d'apprentissage, SGD / Momentum / Adam, régularisation L1/L2, Dropout, arrêt anticipé), le perceptron multicouche (MLP) est **implémenté intégralement en NumPy** — avec vérification numérique du gradient — puis intégré à l'API scikit-learn (`fit`, `predict_proba`, `Pipeline`, validation croisée).
#
# ### 4.1 Rappels théoriques
# Réseau à $L$ couches : $a^{(0)}=x$, puis pour $l=1..L$ : $z^{(l)}=a^{(l-1)}W^{(l)}+b^{(l)}$, $a^{(l)}=g(z^{(l)})$ (ReLU, tanh ou sigmoïde pour les couches cachées), sortie $\hat p=\sigma(z^{(L)})$.
# **Perte** (entropie croisée pondérée par classe, + régularisation) :
# $$\mathcal{L}=\frac1n\sum_i w_{y_i}\Big[-y_i\log\hat p_i-(1-y_i)\log(1-\hat p_i)\Big]+\frac{\lambda_2}{2}\sum_l\|W^{(l)}\|_2^2+\lambda_1\sum_l\|W^{(l)}\|_1$$
# **Rétropropagation** : $\delta^{(L)}=\frac{w_{y}}{n}(\hat p-y)$ ; $\delta^{(l)}=\big(\delta^{(l+1)}W^{(l+1)\top}\big)\odot g'(z^{(l)})$ ; $\nabla_{W^{(l)}}\mathcal L=a^{(l-1)\top}\delta^{(l)}+\lambda_2W^{(l)}+\lambda_1\,\mathrm{sign}(W^{(l)})$ ; $\nabla_{b^{(l)}}\mathcal L=\sum_i\delta^{(l)}_i$.
# **Biais** $b^{(l)}$ : translation de la frontière de décision (sans biais, l'hyperplan passe par l'origine).
# **Initialisations** : *Xavier/Glorot* $W\sim\mathcal U(\pm\sqrt{6/(n_{in}+n_{out})})$ (adaptée à tanh/sigmoïde) ; *He* $W\sim\mathcal N(0,2/n_{in})$ (adaptée à ReLU) ; ces règles préservent la variance des activations d'une couche à l'autre.
# **Optimiseurs** (taux d'apprentissage $\eta$) : SGD $\theta\leftarrow\theta-\eta g$ ; Momentum $v\leftarrow\mu v-\eta g,\ \theta\leftarrow\theta+v$ ; Adam $m\leftarrow\beta_1m+(1-\beta_1)g,\ s\leftarrow\beta_2s+(1-\beta_2)g^2,\ \theta\leftarrow\theta-\eta\,\hat m/(\sqrt{\hat s}+\epsilon)$.
# **Régularisation** : $\ell_2$ (décroissance des poids), $\ell_1$ (parcimonie), **Dropout** (chaque neurone caché est éteint avec probabilité $p$ à l'apprentissage, activations rééchelonnées par $1/(1-p)$), **arrêt anticipé** (on s'arrête quand la perte de validation ne s'améliore plus et on restaure les meilleurs poids).

# %%
from sklearn.metrics import average_precision_score

class NumpyMLP(BaseEstimator, ClassifierMixin):
    """Perceptron multicouche binaire écrit en NumPy (compatible scikit-learn)."""
    def __init__(self, hidden=(32,), activation="relu", init="he", optimizer="adam", lr=1e-3, momentum=0.9,
                 l1=0.0, l2=0.0, dropout=0.0, use_bias=True, batch_size=128, epochs=100, early_stopping=True,
                 patience=10, val_fraction=0.1, class_weight="balanced", random_state=0):
        self.hidden, self.activation, self.init, self.optimizer, self.lr, self.momentum = hidden, activation, init, optimizer, lr, momentum
        self.l1, self.l2, self.dropout, self.use_bias, self.batch_size, self.epochs = l1, l2, dropout, use_bias, batch_size, epochs
        self.early_stopping, self.patience, self.val_fraction, self.class_weight, self.random_state = early_stopping, patience, val_fraction, class_weight, random_state

    # ---- activations -------------------------------------------------------
    def _act(self, z):
        if self.activation == "relu": return np.maximum(z, 0)
        if self.activation == "tanh": return np.tanh(z)
        if self.activation == "sigmoid": return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        raise ValueError(self.activation)
    def _dact(self, z):
        if self.activation == "relu": return (z > 0).astype(z.dtype)
        if self.activation == "tanh": return 1 - np.tanh(z) ** 2
        s = 1 / (1 + np.exp(-np.clip(z, -30, 30))); return s * (1 - s)

    # ---- initialisation ----------------------------------------------------
    def _init_params(self, sizes, rng):
        Ws, bs = [], []
        for fi, fo in zip(sizes[:-1], sizes[1:]):
            if self.init == "zeros": W = np.zeros((fi, fo))
            elif self.init == "normal": W = rng.normal(0, 0.01, (fi, fo))
            elif self.init == "xavier": lim = np.sqrt(6 / (fi + fo)); W = rng.uniform(-lim, lim, (fi, fo))
            elif self.init == "he": W = rng.normal(0, np.sqrt(2 / fi), (fi, fo))
            else: raise ValueError(self.init)
            Ws.append(W); bs.append(np.zeros(fo))
        return Ws, bs

    # ---- propagation avant -------------------------------------------------
    def _forward(self, X, Ws, bs, train=False, rng=None):
        A, Zs, masks, a, L = [X], [], [], X, len(Ws)
        for l in range(L):
            z = a @ Ws[l] + bs[l]; Zs.append(z)
            if l < L - 1:
                a = self._act(z)
                if train and self.dropout > 0:
                    m = (rng.random(a.shape) >= self.dropout) / (1 - self.dropout); a = a * m; masks.append(m)
                else: masks.append(None)
            else:
                a = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            A.append(a)
        return A, Zs, masks

    def _data_loss(self, Z, y, w):
        z = Z.ravel(); return np.mean(w * (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))   # entropie croisée stable

    def _reg_loss(self, Ws):
        return 0.5 * self.l2 * sum((W ** 2).sum() for W in Ws) + self.l1 * sum(np.abs(W).sum() for W in Ws)

    # ---- rétropropagation --------------------------------------------------
    def _loss_and_grads(self, X, y, w, Ws, bs, train=False, rng=None):
        A, Zs, masks = self._forward(X, Ws, bs, train, rng); n, L = len(y), len(Ws)
        loss = self._data_loss(Zs[-1], y, w) + self._reg_loss(Ws)
        dz = ((A[-1].ravel() - y) * w / n)[:, None]
        gW, gb = [None] * L, [None] * L
        for l in reversed(range(L)):
            gW[l] = A[l].T @ dz + self.l2 * Ws[l] + self.l1 * np.sign(Ws[l])
            gb[l] = dz.sum(0) if self.use_bias else np.zeros_like(bs[l])
            if l > 0:
                da = dz @ Ws[l].T
                if masks[l - 1] is not None: da = da * masks[l - 1]
                dz = da * self._dact(Zs[l - 1])
        return loss, gW, gb

    # ---- optimiseurs -------------------------------------------------------
    def _update(self, params, grads, st, t):
        for i, (p, g) in enumerate(zip(params, grads)):
            if self.optimizer == "sgd": p -= self.lr * g
            elif self.optimizer == "momentum":
                st["v"][i] = self.momentum * st["v"][i] - self.lr * g; p += st["v"][i]
            elif self.optimizer == "adam":
                b1, b2 = 0.9, 0.999
                st["m"][i] = b1 * st["m"][i] + (1 - b1) * g; st["s"][i] = b2 * st["s"][i] + (1 - b2) * g * g
                p -= self.lr * (st["m"][i] / (1 - b1 ** t)) / (np.sqrt(st["s"][i] / (1 - b2 ** t)) + 1e-8)
            else: raise ValueError(self.optimizer)

    # ---- apprentissage -----------------------------------------------------
    def fit(self, X, y, eval_set=None, track_train=False):
        X = np.asarray(X, float); y = np.asarray(y).astype(int); rng = np.random.RandomState(self.random_state)
        Xv = yv = None
        if eval_set is not None: Xv, yv = np.asarray(eval_set[0], float), np.asarray(eval_set[1]).astype(int)
        elif self.early_stopping:
            X, Xv, y, yv = train_test_split(X, y, test_size=self.val_fraction, stratify=y, random_state=self.random_state)
        cw = len(y) / (2 * np.bincount(y)) if self.class_weight == "balanced" else np.ones(2)
        wt, wv = cw[y], (cw[yv] if yv is not None else None)
        sizes = [X.shape[1], *self.hidden, 1]; Ws, bs = self._init_params(sizes, rng)
        params = Ws + bs; st = {k: [np.zeros_like(p) for p in params] for k in ("v", "m", "s")}
        self.history_ = {"loss": [], "train_loss": [], "val_loss": [], "val_ap": []}
        best, best_ep, wait, t = (np.inf, None, 0, 0)
        for ep in range(self.epochs):
            perm = rng.permutation(len(y)); run = 0.0
            for s in range(0, len(y), self.batch_size):
                idx = perm[s:s + self.batch_size]; t += 1
                loss, gW, gb = self._loss_and_grads(X[idx], y[idx], wt[idx], Ws, bs, True, rng)
                self._update(params, gW + gb, st, t); run += loss * len(idx)
            self.history_["loss"].append(run / len(y))
            if track_train:
                _, Zs, _ = self._forward(X, Ws, bs); self.history_["train_loss"].append(self._data_loss(Zs[-1], y, wt))
            if Xv is not None:
                _, Zs, _ = self._forward(Xv, Ws, bs); vl = self._data_loss(Zs[-1], yv, wv)
                self.history_["val_loss"].append(vl); self.history_["val_ap"].append(average_precision_score(yv, Zs[-1].ravel()))
                if self.early_stopping:
                    if vl < best - 1e-5: best, best_ep, wait = vl, ep, 0; snap = ([W.copy() for W in Ws], [b.copy() for b in bs])
                    else:
                        wait += 1
                        if wait >= self.patience: break
        if self.early_stopping and Xv is not None and best_ep is not None:
            Ws[:], bs[:] = snap; self.best_epoch_ = best_ep
        self.Ws_, self.bs_, self.n_epochs_, self.classes_ = Ws, bs, ep + 1, np.array([0, 1])
        return self

    def decision_function(self, X):
        _, Zs, _ = self._forward(np.asarray(X, float), self.Ws_, self.bs_); return Zs[-1].ravel()
    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-np.clip(self.decision_function(X), -30, 30))); return np.c_[1 - p, p]
    def predict(self, X): return (self.decision_function(X) >= 0).astype(int)

# %% [markdown]
# ### 4.2 Vérification de la rétropropagation par différences finies
# On compare le gradient analytique (rétropropagation) au gradient numérique $\frac{\mathcal L(\theta+\epsilon)-\mathcal L(\theta-\epsilon)}{2\epsilon}$ sur un petit réseau, avec pondération des classes, régularisation $\ell_1+\ell_2$, pour chaque fonction d'activation. Une erreur relative $\lesssim10^{-6}$ valide l'implémentation.

# %%
def gradient_check(activation, seed=0):
    rng = np.random.RandomState(seed); Xg = rng.randn(25, 6); yg = rng.randint(0, 2, 25); wg = np.where(yg == 1, 2.0, 0.7)
    m = NumpyMLP(hidden=(5, 4), activation=activation, init="xavier", l1=0.01, l2=0.02)
    Ws, bs = m._init_params([6, 5, 4, 1], rng); bs = [b + 0.1 * rng.randn(*b.shape) for b in bs]
    _, gW, gb = m._loss_and_grads(Xg, yg, wg, Ws, bs)
    params, grads, eps, errs = Ws + bs, gW + gb, 1e-6, []
    for P, G in zip(params, grads):
        for idx in np.ndindex(P.shape):
            old = P[idx]; P[idx] = old + eps; lp = m._loss_and_grads(Xg, yg, wg, Ws, bs)[0]
            P[idx] = old - eps; lm = m._loss_and_grads(Xg, yg, wg, Ws, bs)[0]; P[idx] = old
            num = (lp - lm) / (2 * eps); errs.append(abs(num - G[idx]) / max(1e-8, abs(num) + abs(G[idx])))
    return max(errs), np.mean(errs)

gc = pd.DataFrame({a: gradient_check(a) for a in ["relu", "tanh", "sigmoid"]}, index=["erreur relative max", "erreur relative moyenne"]).T
display(gc.style.format("{:.2e}"))
assert (gc["erreur relative max"] < 1e-5).all(), "Gradient incorrect"
print("✔ Rétropropagation validée (L1 + L2 + pondération + biais, 3 activations).")

# %% [markdown]
# ### 4.3 Jeu d'expérimentation interne
# Les expériences de ce paragraphe (initialisation, optimiseurs, régularisation, biais) utilisent une **partition interne du jeu d'entraînement** (80 % apprentissage / 20 % validation, stratifiée). Le jeu de test reste inutilisé.

# %%
prep_nn = make_prep().fit(Xtr)
Zall = prep_nn.transform(Xtr)
Zfit, Zval, yfit, yval = train_test_split(Zall, ytr, test_size=0.2, stratify=ytr, random_state=SEED)
print("Apprentissage :", Zfit.shape, "| validation :", Zval.shape)

def run_nn(seed=SEED, epochs=60, track=True, **kw):
    m = NumpyMLP(random_state=seed, epochs=epochs, early_stopping=kw.pop("early_stopping", False), **kw)
    return m.fit(Zfit, yfit, eval_set=(Zval, yval), track_train=track)

# %% [markdown]
# ### 4.4 Initialisation des poids : Xavier/Glorot et He
# **(a) Statistiques des activations à l'initialisation** dans un réseau profond (8 couches cachées de 100 neurones) : avec une initialisation trop petite, le signal **s'évanouit** de couche en couche ; avec zéros, tous les neurones d'une couche restent identiques (symétrie jamais brisée).

# %%
def activation_std(init, activation, depth=8, width=100, seed=0):
    m = NumpyMLP(hidden=(width,) * depth, activation=activation, init=init)
    Ws, bs = m._init_params([Zfit.shape[1], *m.hidden, 1], np.random.RandomState(seed))
    A, _, _ = m._forward(Zfit[:2000], Ws, bs); return [a.std() for a in A[1:-1]]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
for ax, act in zip(axes, ["tanh", "relu"]):
    for init, c in zip(["zeros", "normal", "xavier", "he"], ["gray", "#C44E52", "#4C72B0", "#55A868"]):
        ax.plot(range(1, 9), activation_std(init, act), marker="o", label={"normal": "N(0 ; 0,01²)", "zeros": "zéros", "xavier": "Xavier/Glorot", "he": "He"}[init], color=c)
    ax.set_yscale("symlog", linthresh=1e-8); ax.set_title(f"Écart-type des activations — {act}"); ax.set_xlabel("couche cachée"); ax.legend(fontsize=8)
savefig("08_init_activation_std")

# %% [markdown]
# **(b) Effet sur l'apprentissage** : réseau ReLU à 6 couches cachées (64 neurones), Adam, 40 époques — pour quatre initialisations.

# %%
def exp_init():
    out = {}
    for init in ["zeros", "normal", "xavier", "he"]:
        m = run_nn(hidden=(64,) * 6, activation="relu", init=init, optimizer="adam", lr=1e-3, epochs=40)
        out[init] = dict(h=m.history_, ap=m.history_["val_ap"][-1])
    return out
EI = cached("nn_init", exp_init)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for init, c in zip(EI, ["gray", "#C44E52", "#4C72B0", "#55A868"]):
    axes[0].plot(EI[init]["h"]["train_loss"], color=c, label=init); axes[1].plot(EI[init]["h"]["val_loss"], color=c, label=init)
axes[0].set_title("Perte d'apprentissage"); axes[1].set_title("Perte de validation")
for a in axes: a.set_xlabel("époque"); a.legend()
savefig("09_init_training")
print("PR-AUC validation finale :", {k: round(v["ap"], 3) for k, v in EI.items()})

# %% [markdown]
# ### 4.5 Optimiseurs (SGD, Momentum, Adam) et taux d'apprentissage
# MLP à deux couches cachées (64, 32), ReLU, initialisation He, 50 époques, pour chaque combinaison optimiseur × taux d'apprentissage.

# %%
def exp_opt():
    res = {}
    for opt in ["sgd", "momentum", "adam"]:
        for lr in [1e-4, 1e-3, 1e-2, 1e-1]:
            m = run_nn(hidden=(64, 32), optimizer=opt, lr=lr, epochs=50)
            res[(opt, lr)] = dict(h=m.history_, ap=m.history_["val_ap"][-1], loss=m.history_["val_loss"][-1], best_loss=min(m.history_["val_loss"]))
    return res
EO = cached("nn_optim", exp_opt)
tab = pd.DataFrame([{"optimiseur": k[0], "lr": k[1], "perte val. finale": v["loss"], "PR-AUC val. finale": v["ap"]} for k, v in EO.items()])
display(tab.pivot(index="optimiseur", columns="lr", values="PR-AUC val. finale").loc[["sgd", "momentum", "adam"]].round(3).style.background_gradient(cmap="Greens", axis=None).format("{:.3f}").set_caption("PR-AUC de validation après 50 époques"))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
for ax, opt in zip(axes, ["sgd", "momentum", "adam"]):
    for lr, c in zip([1e-4, 1e-3, 1e-2, 1e-1], sns.color_palette("viridis", 4)):
        ax.plot(EO[(opt, lr)]["h"]["val_loss"], color=c, label=f"lr = {lr:g}")
    ax.set_title({"sgd": "SGD", "momentum": "Momentum (μ=0,9)", "adam": "Adam"}[opt]); ax.set_xlabel("époque"); ax.legend(fontsize=8)
axes[0].set_ylabel("perte de validation")
savefig("10_optimizers")

# %% [markdown]
# ### 4.6 Biais
# Comparaison avec / sans termes de biais $b^{(l)}$ (mêmes graines, 5 répétitions) : sans biais, chaque neurone est contraint de passer par l'origine, ce qui réduit l'expressivité.

# %%
def exp_bias():
    r = []
    for ub in [True, False]:
        for s in range(5):
            m = run_nn(seed=s, hidden=(32, 16), use_bias=ub, lr=3e-3, epochs=40, track=False); r.append(dict(biais=ub, graine=s, val_ap=m.history_["val_ap"][-1], val_loss=m.history_["val_loss"][-1]))
    return pd.DataFrame(r)
EB = cached("nn_bias", exp_bias)
display(EB.groupby("biais")[["val_ap", "val_loss"]].agg(["mean", "std"]).round(4))

# %% [markdown]
# ### 4.7 Régularisation : L1, L2, Dropout, arrêt anticipé
# Réseau volontairement **sur-dimensionné** (128-64-32, 150 époques, Adam 1e-3) : sans régularisation il sur-apprend (la perte de validation remonte alors que celle d'apprentissage continue de baisser). Comparaison de chaque technique seule, puis combinée.

# %%
def exp_reg():
    cfg = {"Aucune": {}, "L2 (λ=1e-2)": dict(l2=1e-2), "L1 (λ=1e-3)": dict(l1=1e-3), "Dropout (p=0,4)": dict(dropout=0.4),
           "Arrêt anticipé (patience 10)": dict(early_stopping=True, patience=10), "L2 + Dropout + arrêt anticipé": dict(l2=1e-3, dropout=0.3, early_stopping=True, patience=10)}
    out = {}
    for k, kw in cfg.items():
        m = run_nn(hidden=(128, 64, 32), lr=1e-3, epochs=150, **kw)
        h = m.history_; out[k] = dict(h=h, best_ep=int(np.argmin(h["val_loss"])), best_loss=min(h["val_loss"]), best_ap=max(h["val_ap"]), n_ep=m.n_epochs_)
    return out
ER = cached("nn_reg", exp_reg)
fig, axes = plt.subplots(2, 3, figsize=(15, 6.2), sharey=True)
for ax, (k, v) in zip(axes.ravel(), ER.items()):
    ax.plot(v["h"]["train_loss"], color=C_NEG, label="apprentissage"); ax.plot(v["h"]["val_loss"], color=C_POS, label="validation")
    ax.axvline(v["best_ep"], color="k", ls=":", lw=1); ax.set_title(k, fontsize=10); ax.set_xlabel("époque"); ax.set_ylim(0.15, 1.3)
axes[0, 0].legend(); axes[0, 0].set_ylabel("perte"); axes[1, 0].set_ylabel("perte")
axes[0, 0].text(0.5, 0.82, "la perte de validation\nsort de l'échelle (> 3)", transform=axes[0, 0].transAxes, fontsize=8, color=C_POS)
savefig("11_regularization")
display(pd.DataFrame({k: dict(zip(["époques effectuées", "meilleure époque", "meilleure perte val.", "meilleure PR-AUC val."], [v["n_ep"], v["best_ep"], v["best_loss"], v["best_ap"]])) for k, v in ER.items()}).T.round(3))

# %% [markdown]
# ### 4.8 Réseaux optimisés dans la validation croisée
# Deux architectures sont réglées par recherche aléatoire (critère PR-AUC, validation croisée à 5 plis, prétraitement dans le pipeline), avec Adam, initialisation He, pondération des classes et **arrêt anticipé** (10 % de chaque pli d'entraînement réservés à la validation interne) :
# * **MLP** : une couche cachée ;
# * **Réseau profond** : 3 à 4 couches cachées avec Dropout.

# %%
mlp_pipe = mk(NumpyMLP(optimizer="adam", init="he", epochs=80, patience=8, batch_size=128, random_state=SEED))
fit_eval("mlp", "MLP (1 couche cachée)", "Réseaux de neurones", mlp_pipe,
         grid={"clf__hidden": [(16,), (32,), (64,)], "clf__lr": [3e-4, 1e-3, 3e-3], "clf__l2": [0, 1e-4, 1e-3, 1e-2],
               "clf__activation": ["relu", "tanh"]}, n_iter=6)

# %%
deep_pipe = mk(NumpyMLP(optimizer="adam", init="he", activation="relu", epochs=80, patience=8, batch_size=128, random_state=SEED))
fit_eval("deep", "Réseau profond (+Dropout)", "Réseaux de neurones", deep_pipe,
         grid={"clf__hidden": [(128, 64, 32), (64, 64, 32, 16), (128, 128, 64)], "clf__dropout": [0.1, 0.3, 0.5],
               "clf__l2": [0, 1e-4, 1e-3], "clf__lr": [3e-4, 1e-3, 3e-3]}, n_iter=6)
style_table(results_table(["Réseaux de neurones", "Linéaire"]))
