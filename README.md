# 🛒 De la navigation à l'achat
**Prédiction de l'intention d'achat et segmentation des sessions e-commerce**
Projet Machine Learning — Master ISI (S1, 2026–2027) · Université Cadi Ayyad
Auteurs : Razan EL BARKI, Chaymae LAHMAMA · Encadrant : M. Fahd Kalloubi

---

## 1. Présentation
Le projet analyse 12 330 sessions de navigation d'un site marchand (UCI *Online Shoppers Purchasing Intention*, ID 468) selon deux axes complémentaires :

| Tâche | Objectif | Méthodes |
|---|---|---|
| **Classification supervisée** | Prédire `Revenue` (achat / pas d'achat) | 19 modèles : linéaires, arbres, règles, KNN, Naïve Bayes, réseau bayésien, SVM à noyaux, **réseaux de neurones (NumPy)**, ensembles |
| **Non supervisé** | Identifier des profils de navigation (sans utiliser `Revenue`) | K-Means (aléatoire / K-Means++), hiérarchique, DBSCAN |
| **Déploiement** | Utiliser le meilleur modèle en conditions réelles | Application web **Streamlit** (prédiction d'une session ou d'un fichier CSV, profil de navigation, mode précoce sans `PageValues`) |

Un **protocole sans fuite de données** est appliqué : séparation stratifiée 80/20, validation croisée à 5 plis, prétraitement dans des `Pipeline`, test utilisé une seule fois. Une **application Streamlit** permet d'utiliser le meilleur modèle en conditions réelles.

## 2. Résultats clés
| Résultat | Valeur |
|---|---|
| Meilleur modèle (Gradient Boosting) | PR-AUC test **0,753** · ROC-AUC **0,936** · F1 0,683 (seuil optimisé) |
| Random Forest / réseaux de neurones | 0,743 / 0,741–0,742 (PR-AUC) — statistiquement indiscernables (IC95 ≈ ±0,04) |
| Référence Dummy | PR-AUC 0,16 |
| Sans la variable `PageValues` | PR-AUC ≈ 0,36 pour tous les modèles |
| Profils de navigation (K-Means, k = 3) | Visiteurs de passage (7 %, 0,5 % d'achat) · Navigateurs standards (74 %, 14,9 %) · Explorateurs engagés (19 %, 24,0 %) |

## 3. Structure du dépôt
```
.
├── projet_ml.ipynb          # Notebook complet, exécuté et commenté (11 sections)
├── rapport_final.docx       # Rapport final
├── presentation.pptx        # Présentation (14 diapositives)
├── app.py                   # Application Streamlit
├── train_export.py          # Entraîne et exporte les modèles de l'application
├── requirements.txt         # Dépendances Python
├── data/
│   └── online_shoppers_intention.csv     # Données UCI (CC BY 4.0)
├── models/                  # Modèles exportés (joblib) + meta.json (métriques, seuils)
├── figures/                 # Figures du notebook (PNG)
├── results/                 # Tableaux de résultats (CSV)
└── nb/                      # Sources du notebook par section (format jupytext)
```

## 4. Installation
Python ≥ 3.10 recommandé.
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## 5. Utilisation
### 5.1 Notebook
```bash
jupyter lab projet_ml.ipynb
```
Le notebook est fourni **déjà exécuté**. Pour le réexécuter : *Run All* (≈ 25 min sur 1 CPU ; les calculs lourds sont mis en cache dans `cache/`). Pour tout recalculer, mettre `FORCE = True` dans la cellule §0. Graine : `SEED = 42`.

### 5.2 Application Streamlit
```bash
python train_export.py     # (une seule fois) régénère models/ — déjà fourni dans l'archive
streamlit run app.py       # ouvre http://localhost:8501
```
L'application propose trois onglets :
1. **Une session** : saisie des caractéristiques → probabilité d'achat, décision (seuil 0,68), profil de navigation, facteurs explicatifs (analyse par perturbation).
2. **Fichier CSV** : prédiction par lot (mêmes colonnes que le jeu UCI, sans `Revenue`) et téléchargement des résultats. Un fichier modèle est téléchargeable dans l'onglet.
3. **À propos** : métriques du modèle, profils, limites.

Deux modes : *fin de session* (avec `PageValues`, PR-AUC 0,753) et *précoce* (sans `PageValues`, PR-AUC 0,359, bien moins fiable).

## 6. Méthodologie en bref
- **Prétraitement** : doublons exacts supprimés (125), `log(1+x)` + standardisation des variables numériques, one-hot des variables nominales, 65 variables en entrée des modèles.
- **Réglage** : recherche en grille/aléatoire dans la validation croisée, critère PR-AUC ; déséquilibre traité par pondération des classes (SMOTE et sur/sous-échantillonnage comparés).
- **Réseaux de neurones** : MLP en NumPy (rétropropagation validée par différences finies, initialisations Xavier/He, SGD/Momentum/Adam, L1/L2, Dropout, arrêt anticipé).
- **Sélection de variables** : information mutuelle, RFE, L1, importance des arbres, ACP.
- **Évaluation** : accuracy, précision, rappel, F1, Macro-F1, exactitude équilibrée, ROC-AUC, PR-AUC, matrices de confusion, bootstrap ; clustering : silhouette, Davies–Bouldin, Calinski–Harabasz, ARI/NMI a posteriori.

## 7. Limites
- Un seul site et une seule année ; un seul découpage 80/20 (382 achats en test).
- Caractéristiques **agrégées** de session : pas de prédiction dès le premier clic.
- `PageValues` incorpore de l'information liée aux transactions : les scores « avec » correspondent à une prédiction de fin de session.
- L'application est une démonstration académique, à valider avant tout usage opérationnel.

## 8. Données et licence
Sakar, C. O. et Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. DOI : 10.24432/C5F88Q — licence CC BY 4.0.
