"""Application Streamlit : prédiction de l'intention d'achat et profil de navigation d'une session e-commerce.
Lancement : streamlit run app.py   (après `python train_export.py` pour générer models/)"""
import json, io
import numpy as np, pandas as pd, joblib, streamlit as st

st.set_page_config(page_title="De la navigation à l'achat", page_icon="🛒", layout="wide")
FEATURES = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates",
            "PageValues", "SpecialDay", "Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]
NUMERIC = [c for c in FEATURES if c not in ("Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend")]

@st.cache_resource
def load():
    meta = json.load(open("models/meta.json", encoding="utf-8"))
    return meta, {"full": joblib.load("models/model_full.joblib"), "nopv": joblib.load("models/model_no_pv.joblib")}, joblib.load("models/segmentation.joblib")
try:
    META, MODELS, SEG = load()
except FileNotFoundError:
    st.error("Modèles introuvables : exécutez d'abord `python train_export.py`."); st.stop()

def predict(df, key):
    v = META["variants"]["model_full" if key == "full" else "model_no_pv"]; p = MODELS[key].predict_proba(df[FEATURES])[:, 1]
    return p, v["threshold"]
def segment(df):
    Z = df[SEG["cols"]].astype(float).copy(); Z[SEG["log"]] = np.log1p(Z[SEG["log"]])
    return [SEG["names"][SEG["rank"][k]] for k in SEG["kmeans"].predict(SEG["scaler"].transform(Z))]

st.title("🛒 De la navigation à l'achat")
st.caption("Prédiction de l'intention d'achat et profil de navigation d'une session e-commerce — projet Machine Learning, Master ISI (Cadi Ayyad)")
mode = st.sidebar.radio("Mode du modèle", ["Fin de session (avec PageValues)", "Précoce (sans PageValues)"],
                        help="PageValues est une mesure Google Analytics construite en partie à partir des transactions : elle n'est disponible qu'en fin de session. Sans elle, la prédiction est bien moins fiable.")
key = "full" if mode.startswith("Fin") else "nopv"; V = META["variants"]["model_full" if key == "full" else "model_no_pv"]
st.sidebar.metric("PR-AUC du modèle (test)", f"{V['test_pr_auc']:.3f}"); st.sidebar.metric("F1 (test, seuil optimisé)", f"{V['test_f1']:.3f}")
st.sidebar.caption(f"Seuil de décision : {V['threshold']:.2f} · modèle : Gradient Boosting")
tab1, tab2, tab3 = st.tabs(["Une session", "Fichier CSV", "À propos"])

with tab1:
    D = META["defaults"]; c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Pages visitées")
        adm = st.number_input("Pages administratives", 0, 50, int(D["Administrative"])); adm_d = st.number_input("Durée administrative (s)", 0.0, 4000.0, float(D["Administrative_Duration"]))
        inf = st.number_input("Pages informatives", 0, 30, int(D["Informational"])); inf_d = st.number_input("Durée informative (s)", 0.0, 3000.0, float(D["Informational_Duration"]))
        prod = st.number_input("Pages produits", 0, 800, int(D["ProductRelated"])); prod_d = st.number_input("Durée sur les produits (s)", 0.0, 80000.0, float(round(D["ProductRelated_Duration"])))
    with c2:
        st.subheader("Indicateurs d'engagement")
        bounce = st.slider("Taux de rebond", 0.0, 0.2, float(D["BounceRates"]), 0.001, format="%.3f"); exit_ = st.slider("Taux de sortie", 0.0, 0.2, float(D["ExitRates"]), 0.001, format="%.3f")
        pv = st.number_input("PageValues", 0.0, 400.0, 0.0, disabled=(key == "nopv"), help="Désactivée en mode précoce."); sd = st.select_slider("Proximité d'un jour spécial", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 0.0)
    with c3:
        st.subheader("Contexte")
        month = st.selectbox("Mois", META["choices"]["Month"], index=META["choices"]["Month"].index("Nov")); visitor = st.selectbox("Type de visiteur", META["choices"]["VisitorType"], index=2)
        weekend = st.checkbox("Week-end"); os_ = st.selectbox("Système d'exploitation (code)", META["choices"]["OperatingSystems"], index=1)
        br = st.selectbox("Navigateur (code)", META["choices"]["Browser"], index=1); rg = st.selectbox("Région (code)", META["choices"]["Region"], index=0); tr = st.selectbox("Type de trafic (code)", META["choices"]["TrafficType"], index=1)
    row = pd.DataFrame([dict(Administrative=adm, Administrative_Duration=adm_d, Informational=inf, Informational_Duration=inf_d, ProductRelated=prod, ProductRelated_Duration=prod_d,
                             BounceRates=bounce, ExitRates=exit_, PageValues=0.0 if key == "nopv" else pv, SpecialDay=sd, Month=month, OperatingSystems=os_, Browser=br, Region=rg,
                             TrafficType=tr, VisitorType=visitor, Weekend=int(weekend))])
    p, thr = predict(row, key); p = float(p[0]); st.divider(); a, b, c = st.columns([1, 1, 1.2])
    a.metric("Probabilité d'achat", f"{p:.1%}", f"{p - META['base_rate']:+.1%} vs moyenne ({META['base_rate']:.1%})")
    b.metric("Décision", "ACHAT probable" if p >= thr else "Achat peu probable", help=f"Seuil = {thr:.2f}, optimisé sur le F1 en validation croisée")
    c.metric("Profil de navigation", segment(row)[0]); st.progress(min(p, 1.0), text=f"{p:.1%} (seuil {thr:.0%})")
    st.markdown("**Facteurs qui influencent cette prédiction** — effet sur la probabilité lorsque chaque variable est remplacée par sa valeur médiane :")
    eff = {}
    for f in NUMERIC:
        if key == "nopv" and f == "PageValues": continue
        r2 = row.copy(); r2[f] = D[f]; eff[f] = p - float(predict(r2, key)[0][0])
    eff = pd.Series(eff); eff = eff.reindex(eff.abs().sort_values(ascending=False).index[:6])[::-1]
    st.bar_chart(eff.rename("contribution (points de probabilité)"), horizontal=True)
    st.caption("Lecture : une barre positive signifie que la valeur saisie *augmente* la probabilité d'achat par rapport à une session « médiane ». Analyse par perturbation, non causale.")

with tab2:
    st.write("Chargez un fichier CSV contenant les colonnes de la session (mêmes noms que le jeu UCI `online_shoppers_intention.csv`, sans `Revenue`).")
    tmpl = pd.DataFrame([row.iloc[0]]); st.download_button("Télécharger un modèle de fichier", tmpl.to_csv(index=False).encode(), "modele_sessions.csv", "text/csv")
    up = st.file_uploader("Fichier CSV", type="csv")
    if up is not None:
        d = pd.read_csv(up); miss = [c for c in FEATURES if c not in d.columns]
        if miss: st.error(f"Colonnes manquantes : {', '.join(miss)}")
        else:
            d["Weekend"] = d["Weekend"].astype(str).str.lower().isin(["1", "true"]).astype(int)
            if key == "nopv": d["PageValues"] = 0.0
            pr, thr = predict(d, key); out = d.copy(); out["proba_achat"] = pr.round(4); out["decision"] = np.where(pr >= thr, "ACHAT probable", "peu probable"); out["profil"] = segment(d)
            m1, m2, m3 = st.columns(3); m1.metric("Sessions", len(out)); m2.metric("Achats probables", int((pr >= thr).sum())); m3.metric("Probabilité moyenne", f"{pr.mean():.1%}")
            st.dataframe(out, use_container_width=True); st.download_button("Télécharger les prédictions", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")
            if "Revenue" in d.columns: st.info("La colonne Revenue est ignorée pour la prédiction.")

with tab3:
    st.markdown(f"""
**Modèle** : Gradient Boosting par histogrammes (pondération des classes), meilleur modèle en validation croisée du projet, réentraîné sur les {META['n_sessions']:,} sessions dédoublonnées du jeu *Online Shoppers Purchasing Intention* (UCI, ID 468).
Les métriques affichées proviennent d'un jeu de test jamais vu à l'entraînement (même découpage que le notebook).""".replace(",", " "))
    st.table(pd.DataFrame({"Mode": ["Fin de session (avec PageValues)", "Précoce (sans PageValues)"], **{lab: [META["variants"][k][m] for k in ("model_full", "model_no_pv")] for lab, m in
                           [("PR-AUC", "test_pr_auc"), ("ROC-AUC", "test_roc_auc"), ("F1", "test_f1"), ("Rappel", "test_recall"), ("Précision", "test_precision")]}}).set_index("Mode").round(3))
    st.markdown("**Profils de navigation (K-Means, k = 3)**")
    st.table(pd.DataFrame(META["segments"]).rename(columns={"name": "Profil", "share": "Part des sessions", "conversion": "Taux d'achat"}).set_index("Profil").style.format("{:.1%}"))
    st.warning("**Limites** : un seul site et une seule année ; caractéristiques agrégées de session (pas de séquence de clics) ; `PageValues` incorpore de l'information liée aux transactions, d'où le mode précoce nettement moins performant ; outil d'aide à la décision, à valider avant tout usage opérationnel.")
