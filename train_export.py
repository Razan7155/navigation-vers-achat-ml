"""Entraîne et exporte les modèles utilisés par l'application Streamlit (app.py).
Usage : python train_export.py   ->  models/model_full.joblib, models/model_no_pv.joblib, models/segmentation.joblib, models/meta.json
Les hyperparamètres sont ceux retenus dans le notebook (Gradient Boosting hist.) ; le modèle final est réentraîné sur les 12 205 sessions."""
import json, numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score, f1_score, recall_score, precision_score
from sklearn.cluster import KMeans

SEED = 42
LOG = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated", "ProductRelated_Duration", "PageValues"]
LIN = ["BounceRates", "ExitRates", "SpecialDay"]; CAT = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]; BIN = ["Weekend"]
CL = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates"]

def prep(exclude=()):
    return ColumnTransformer([("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("scale", StandardScaler())]), [c for c in LOG if c not in exclude]),
                              ("lin", StandardScaler(), [c for c in LIN if c not in exclude]),
                              ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False), CAT), ("bin", "passthrough", BIN)],
                             verbose_feature_names_out=False, sparse_threshold=0.0)
def model(exclude=()):
    return Pipeline([("prep", prep(exclude)), ("clf", HistGradientBoostingClassifier(class_weight="balanced", early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                     max_iter=400, learning_rate=0.03, max_depth=5, min_samples_leaf=20, max_leaf_nodes=31, l2_regularization=0, random_state=SEED))])

df = pd.read_csv("data/online_shoppers_intention.csv").drop_duplicates().reset_index(drop=True)
df["Weekend"] = df["Weekend"].astype(int); df["Revenue"] = df["Revenue"].astype(int)
X, y = df.drop(columns="Revenue"), df["Revenue"].values
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
meta = {"n_sessions": int(len(df)), "base_rate": float(y.mean()), "variants": {}}
for name, ex in [("model_full", ()), ("model_no_pv", ("PageValues",))]:
    oof = cross_val_predict(model(ex), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(ytr, oof); thr = float(t[np.argmax(2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12))])
    s = model(ex).fit(Xtr, ytr).predict_proba(Xte)[:, 1]; pr = (s >= thr).astype(int)       # métriques honnêtes (test jamais vu à l'entraînement)
    meta["variants"][name] = dict(threshold=thr, test_pr_auc=float(average_precision_score(yte, s)), test_roc_auc=float(roc_auc_score(yte, s)),
                                  test_f1=float(f1_score(yte, pr)), test_recall=float(recall_score(yte, pr)), test_precision=float(precision_score(yte, pr)))
    joblib.dump(model(ex).fit(X, y), f"models/{name}.joblib")                                  # modèle de production : toutes les données
# Segmentation K-Means (k=3), groupes ordonnés par engagement croissant
Z = X[CL].copy(); Z[[c for c in CL if c in LOG]] = np.log1p(Z[[c for c in CL if c in LOG]])
sc = StandardScaler().fit(Z); km = KMeans(3, init="k-means++", n_init=20, random_state=SEED).fit(sc.transform(Z))
order = np.argsort(X.groupby(km.labels_)["ProductRelated_Duration"].mean().values); rank = np.argsort(order)
lab = rank[km.labels_]; names = ["Visiteurs de passage", "Navigateurs standards", "Explorateurs engagés"]
meta["segments"] = [dict(name=names[g], share=float((lab == g).mean()), conversion=float(y[lab == g].mean())) for g in range(3)]
joblib.dump(dict(scaler=sc, kmeans=km, rank=rank, names=names, cols=CL, log=[c for c in CL if c in LOG]), "models/segmentation.joblib")
meta["defaults"] = {c: float(X[c].median()) for c in X.select_dtypes("number").columns}
meta["choices"] = {c: sorted(X[c].unique().tolist()) for c in CAT}
meta["maxima"] = {c: float(X[c].quantile(.995)) for c in LOG + LIN}
json.dump(meta, open("models/meta.json", "w"), indent=2, ensure_ascii=False); print(json.dumps(meta["variants"], indent=1)); print(meta["segments"])
