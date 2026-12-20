# IDS multi-classes sur CIC-IDS2017 — Projet de TP « Machine Learning pour la sécurité des réseaux »

Binôme : Mansouri Rania / Lalileche Nihel — Sujet 1 : Système de détection d'intrusions (IDS)

Système de détection d'intrusions multi-classes (BENIGN, DoS/DDoS, PortScan, BruteForce, WebAttack, Bot)
entraîné sur CIC-IDS2017, avec une analyse critique centrée sur la **fuite de données**, le **déséquilibre**
et le **taux de faux positifs**.

## 1. Installation (Anaconda + JupyterLab)
```bash
conda create -n ids python=3.11 -y
conda activate ids
pip install -r requirements.txt
jupyter lab
```
Les notebooks sont dans `notebooks/` et s'ouvrent depuis l'interface Jupyter.

## 2. Données (non versionnées)
1. Télécharger **MachineLearningCSV.zip** depuis la page officielle du CIC (Univ. of New Brunswick) :
   <https://www.unb.ca/cic/datasets/ids-2017.html>
2. Décompresser les 8 fichiers `.csv` dans `data/raw/` (ou pointer un autre dossier avec `CICIDS_DIR`).
3. Vérifier les fichiers : `python tools/check_dataset.py` (attendu : 8 fichiers).
Version utilisée : MachineLearningCVE (8 fichiers CSV, 79 colonnes dont Label, sans IP ni horodatage).

## 3. Exécution
Les notebooks s'exécutent **dans l'ordre** (chacun lit la sortie du précédent) :

| Notebook | Étape du sujet | Sortie |
|---|---|---|
| `01_eda` | 1. Exploration et visualisations | `data/processed/clean.pkl`, figures `01_*` |
| `02_preprocessing` | 2. Prétraitement et déséquilibre | `split.joblib`, comparaison des stratégies |
| `03_features` | 3. Sélection de variables | importances, avec/sans sélection |
| `04_models` | 4. ≥ 3 algorithmes + validation croisée | `models/*.joblib`, tableaux CV |
| `05_evaluation` | 5. Évaluation orientée sécurité | métriques test, PR-AUC, FPR, temps |
| `06_robustness_leakage` | 6. Analyse critique | tests anti-fuite, généralisation |
| (rapport) | 7. Proposition de déploiement | section dédiée du rapport |


Paramètres optionnels (à définir dans Anaconda Prompt **avant** `JupyterLab`) :

- Windows : `set SUBSAMPLE_FRAC=0.3`
- Linux/Mac : `export SUBSAMPLE_FRAC=0.3`

| Variable | Rôle | Défaut |
|---|---|---|
| `CICIDS_DIR` | Dossier des CSV | `data/raw/` |
| `SUBSAMPLE_FRAC` | Fraction de flux chargée (utile si peu de RAM) | 1.0 |
| `CAP_PER_CLASS` | Plafond d'exemples par classe dans le train | 100000 |
| `DEV_PER_CLASS` | Taille max par classe du sous-échantillon de réglage | 15000 |
| `IMBALANCE` | Stratégie : none / class_weight / undersample / smote | class_weight |
| `N_ITER` | Nombre de combinaisons testées par RandomizedSearchCV | voir `src/config.py` |

**Valeurs utilisées pour tous les résultats du rapport :** `SUBSAMPLE_FRAC=0.3`, `IMBALANCE=class_weight`, `RANDOM_STATE=42` (graine fixe). Le défaut de `SUBSAMPLE_FRAC` est 1.0 (données complètes), mais nous avons travaillé sur 30 % des flux (contrainte de RAM).



## 4. Choix méthodologiques (résumé)
- Les groupes de flux strictement identiques mais portant des labels contradictoires sont retirés ; les doublons cohérents sont dédoublonnés avant le split. Split stratifié 80/20, `random_state=42`.
- Une partie du train (20 %) est réservée à la calibration des seuils ; elle ne sert pas à ajuster les modèles. Le train d’ajustement seul est plafonné par classe ; le test conserve sa distribution réelle.
- Prétraitement, sélection, SMOTE/sous-échantillonnage **dans un Pipeline** → ajustés sur le pli d'entraînement seul.
- Modèles : Régression logistique, Arbre de décision, Random Forest, XGBoost.
- Métriques : précision, rappel, F1 (macro et par classe), PR-AUC one-vs-rest, FPR, MCC, ms/flux.
- Le modèle est choisi à partir des résultats de validation croisée ; le seuil opérationnel est calibré sur la validation réservée ; le test final n’est utilisé que pour mesurer les performances. La réévaluation CV après recherche d’hyperparamètres sur le même `dev` est descriptive et potentiellement optimiste, pas une estimation indépendante.

## 5. Structure
```
src/        config, loading, preprocessing, models, evaluation, utils
notebooks/  01..06 (.ipynb)
results/    figures/ et tables/ (générés)
report/     rapport final (PDF)
tools/      check_dataset.py (vérification des CSV)
```

## 6. Résultats
Les résultats détaillés (tableaux, courbes, analyse critique) sont dans le rapport (`report/`).
Les tableaux bruts et les figures générés par les notebooks sont dans `results/tables/` et `results/figures/`.

## 7. Limites connues
- CIC-IDS2017 : trafic de laboratoire sur 5 jours, attaques scriptées, erreurs d'étiquetage et défauts de
  CICFlowMeter documentés (Engelen et al. 2021 ; Lanvin et al. 2022).
- Le split « chronologique » utilise l'ordre des lignes du CSV (approximation du temps).
- Heartbleed (4 flux) et Infiltration (8 flux) dans l'échantillon à 30 % (11 et 36 sur le dataset complet) : retirés, trop peu d'exemples.
- Travail sur un échantillon de 30 % des flux (SUBSAMPLE_FRAC=0.3), à cause de la RAM disponible : les chiffres du rapport portent sur cet échantillon.

## 8. Sources et références
La bibliographie complète est dans le rapport (`report/`). Références principales :
- Sharafaldin, Lashkari, Ghorbani (2018), jeu de données CIC-IDS2017.
- Engelen et al. (2021) et Lanvin et al. (2022), erreurs connues de CIC-IDS2017.

Code et outils : le code (`src/`, `notebooks/`) a été réalisé avec l'aide de Claude IA, puis exécuté, relu, adapté et compris par nous. Bibliothèques : scikit-learn, imbalanced-learn, XGBoost, pandas, matplotlib, seaborn. 
