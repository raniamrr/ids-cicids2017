"""Configuration centrale du projet (chemins, graine, paramètres globaux).

Tous les paramètres peuvent être surchargés par variables d'environnement,
par exemple : CICIDS_DIR=/chemin/vers/csv CAP_PER_CLASS=50000 jupyter lab
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CICIDS_DIR", ROOT / "data" / "raw"))
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR = ROOT / "results" / "tables"
for _d in (PROC_DIR, MODEL_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Fraction de flux gardée au chargement (1.0 = tout). Mettre 0.3 si la RAM est limitée.
SUBSAMPLE_FRAC = float(os.environ.get("SUBSAMPLE_FRAC", 1.0))
# Plafond de flux par classe dans le jeu d'ENTRAÎNEMENT (le test garde la distribution réelle).
CAP_PER_CLASS = int(os.environ.get("CAP_PER_CLASS", 100_000))
# Taille max par classe du sous-échantillon "dev" utilisé pour CV / réglage (rapide).
DEV_PER_CLASS = int(os.environ.get("DEV_PER_CLASS", 15_000))
TEST_SIZE = 0.2
# Part du train réservée à la calibration des seuils (jamais utilisée pour ajuster les modèles).
VALIDATION_SIZE = 0.20

# Stratégie de déséquilibre retenue pour la suite : none | class_weight | undersample | smote
IMBALANCE = os.environ.get("IMBALANCE", "class_weight")
SELECT_THRESHOLD = "median"   # seuil SelectFromModel
CORR_THRESHOLD = 0.95

# Familles d'attaques (ordre fixe : BENIGN = classe 0)
CLASS_ORDER = ["BENIGN", "DoS_DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
